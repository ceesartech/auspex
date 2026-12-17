# Operations runbook

Working playbook for routine operations + incident response. Keep
this in the repo so future-you (or anyone else) can find it. Add
new sections as patterns emerge.

## Database backups + restore

### Daily backup

The `db_backup_daily` Airflow DAG runs `scripts/backup_postgres.py`
at 02:00 UTC every day. The script:

1. Writes a compressed `pg_dump` to `/app/backups/` inside the api
   container (bind-mounted to `/opt/auspex/backups/` on the host).
   Files named `<database>-YYYY-MM-DDTHHMMSSZ.dump`, on prod
   `betting_system-…dump`.
2. Uploads it to Backblaze B2 when `BACKUP_S3_BUCKET` is set (prod: yes)
   and HEAD-verifies the upload.
3. Rotates the local dumps: never the one it just wrote; with B2, keeps at
   most `BACKUP_LOCAL_KEEP` (3) and none older than 7 days, deleting an older
   one only after a HEAD on its own B2 copy shows the same byte size; without
   B2, only the 7-day age rule. A dump that never reached B2 (its upload
   failed, or the run used `--skip-upload`) answers the HEAD with a 404:
   rotation then uploads it, verifies the size and only then deletes it, so
   one failed upload does not turn later runs red. Anything else it cannot
   verify (B2 unreachable, an auth error, a copy of a different size, a failed
   re-upload or delete) keeps the file, logs an ERROR naming it, and exits 3.
   Every ops wrapper triggers this DAG for its pre-write backup, so a busy
   ops day used to pile up 20+ dumps under the age-only rule. On such a day an
   earlier wrapper's pre-write dump leaves the VM within hours: a reversal
   that needs a dump older than the newest 3 downloads it from B2 first
   (restore option b below, with that dump's key instead of the newest).
4. Optionally, when `BACKUP_MLFLOW_DB_PATH` (or `--mlflow-db`) is set
   (e.g. `BACKUP_MLFLOW_DB_PATH=/mlflow/mlflow.db` in `.env`, using the
   `mlflow_data:/mlflow` volume mounted on `api`), runs after the PostgreSQL
   dump, upload, and rotation complete: takes an online-safe snapshot of the
   MLflow SQLite database via `sqlite3.Connection.backup()`, atomically writes
   `mlflow-YYYY-MM-DDTHHMMSSZ.sqlite.gz` to `/app/backups/`, uploads and
   HEAD-verifies it under `BACKUP_MLFLOW_S3_PREFIX` (default `mlflow/`) when
   `BACKUP_S3_BUCKET` is configured, and applies the same local rotation rules
   to `mlflow-*.sqlite.gz`. Because it runs after Postgres finishes, an MLflow
   failure never prevents Postgres from uploading to B2 or rotating.

### When db_backup_daily fails

The task log says which exit code and why (`docker compose exec -T
airflow-scheduler airflow dags list-runs db_backup_daily -o json`, then the
task log in the Airflow UI). The DAG retries once after 10 minutes with a
fresh dump.

| Exit | Meaning | What to do |
|---|---|---|
| 1 | `pg_dump` failed (no dump kept), or `DATABASE_URL` is unset | Read the pg_dump stderr tail in the log; check postgres is up. |
| 2 | The dump is local but its upload to B2 failed | Check B2 (credentials in `.env`, endpoint, the B2 status page). Nothing else: the next run's rotation uploads this dump before it deletes it. |
| 3 | The new dump is written and uploaded, but rotation kept an older dump it would have deleted | Each `KEPT <file> (…) — …` ERROR line says why. `HEAD … failed: …` (not a 404) or `the re-upload failed`: B2 was unreachable or refused — fix that, then trigger `db_backup_daily` again. `… is N bytes, the local file M`: the B2 copy differs and is never overwritten automatically — check the local file is a readable dump (`docker compose exec -T api pg_restore --list /app/backups/<file> > /dev/null && echo READABLE`); once a newer dump is confirmed in B2 (the listing below), delete the local file (`rm -v /opt/auspex/backups/<file>`) and trigger the DAG. `the delete failed`: fix the file's ownership (`ls -l /opt/auspex/backups`). |
| 4 | `BACKUP_LOCAL_KEEP` or `BACKUP_LOCAL_RETENTION` is not a valid number (no dump was taken) | Fix the value in `.env`, recreate the api container (`export IMAGE_TAG=$(docker inspect betting-api --format '{{.Config.Image}}' \| cut -d: -f2) && docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.ghcr.yml up -d --pull never api`), trigger the DAG. |
| 5 | PostgreSQL backup, upload, and rotation succeeded, but the optional MLflow SQLite backup, upload, or rotation failed | Check `/mlflow/mlflow.db` exists inside `api` (`docker compose exec -T api ls -la /mlflow`), check B2 permissions/logs for the `mlflow/` prefix, then trigger `db_backup_daily` again. |

A mistyped command-line flag in a manual run also exits 2, but argparse
prints `usage:` first; the DAG passes no flags.

The newest three dumps in B2, with sizes (read-only; it uses the script's own
client, so the signing region is derived from the endpoint):

```bash
docker compose exec -T api python -c "import os,sys; sys.path.insert(0,'/app/scripts'); import backup_postgres as b; s3=b.make_s3_client(os.environ.get('BACKUP_S3_ENDPOINT_URL')); o=[x for p in s3.get_paginator('list_objects_v2').paginate(Bucket=os.environ['BACKUP_S3_BUCKET'],Prefix=os.environ.get('BACKUP_S3_PREFIX','postgres/')) for x in p.get('Contents',[])]; [print(x['Key'],x['Size'],x['LastModified']) for x in sorted(o,key=lambda x:x['LastModified'])[-3:]]"
```

### Initial setup on a fresh host

```bash
# 1. Create the host backups dir owned by the api container's appuser.
#    NOTE: Dockerfile.api uses `useradd -r`, which allocates a SYSTEM uid
#    (999 today, NOT 1000). Hardcoding 1000 broke the first-ever backup
#    run (2026-07-13, "Permission denied") — always resolve it live:
sudo mkdir -p /opt/auspex/backups
sudo chown -R "$(docker compose exec -T api id -u | tr -d '[:space:]'):$(docker compose exec -T api id -g | tr -d '[:space:]')" /opt/auspex/backups

# 2. Rebuild the api image (adds postgresql-client for pg_dump + boto3):
docker compose build api

# 3. (Optional but recommended) Configure offsite upload — see the
#    "Backblaze B2 setup" section below, then continue here.

# 4. Restart the api container so it picks up the new env + bind mount:
docker compose up -d --force-recreate api

# 5. Trigger the DAG manually once to verify end-to-end:
docker compose exec airflow-scheduler airflow dags trigger db_backup_daily

# 6. Verify the dump landed locally:
ls -la /opt/auspex/backups/
#    …and (if B2 configured) remotely — see the verify step in B2 setup.
```

### Backblaze B2 setup (recommended offsite backup)

B2 is the chosen offsite target: ~$0.50/yr for our backup volume,
true DR isolation (separate provider + geography from the Hetzner
prod host, unlike a same-datacenter Hetzner Storage Box), and
S3-compatible so `backup_postgres.py` works with zero code change.

**One-time B2 account + bucket + key (≈10 min, in the B2 web UI):**

1. Sign up at backblaze.com → B2 Cloud Storage (no card required to start).
2. **Buckets → Create a Bucket.** Name it `auspex-backups` (globally
   unique — pick your own if taken). Set **Files in Bucket: Private**.
   Create it.
3. On the bucket page, note the **Endpoint** value, e.g.
   `s3.us-west-004.backblazeb2.com`. The middle token (`us-west-004`)
   is your account region. **A B2 account is single-region** — every
   bucket shares it.
4. **Application Keys → Add a New Application Key.**
   - Name: `pgbackup`
   - Allow access to Bucket(s): select **only** `auspex-backups`
     (least privilege — a leaked key can't touch anything else)
   - Type of Access: **Read and Write**
   - Create. The key is shown **once** — copy both values immediately:
     - `keyID` → this is your `AWS_ACCESS_KEY_ID`
     - `applicationKey` → this is your `AWS_SECRET_ACCESS_KEY`
     (Do NOT use the account Master Key — create the scoped key above.)

**Add to `/opt/auspex/.env` on prod:**

```bash
BACKUP_S3_BUCKET=auspex-backups
BACKUP_S3_ENDPOINT_URL=https://s3.us-west-004.backblazeb2.com   # YOUR endpoint from step 3
AWS_ACCESS_KEY_ID=<B2 keyID>
AWS_SECRET_ACCESS_KEY=<B2 applicationKey>
# AWS_DEFAULT_REGION: NOT needed for B2 — the script auto-derives the
# signing region from the endpoint host. Only set it for real AWS S3.
```

> **Region gotcha (handled automatically):** B2 uses SigV4, which
> requires boto3's signing region to MATCH the region token in the
> endpoint host, or every upload fails with `SignatureDoesNotMatch`.
> `backup_postgres.py` derives the region from `BACKUP_S3_ENDPOINT_URL`
> (`s3.<region>.backblazeb2.com`) so you only have to get the endpoint
> URL right. If you ever see `SignatureDoesNotMatch`, double-check the
> endpoint host matches your bucket's actual region.

> **boto3 version gotcha (handled by pin):** `requirements.txt` pins
> `boto3==1.35.50`, which predates the botocore 1.36 change that turned
> on request checksums and broke B2 ("Unsupported header
> 'x-amz-sdk-checksum-algorithm'"). The script also exports
> `AWS_REQUEST_CHECKSUM_CALCULATION=when_required` as a forward-compat
> safeguard. If you bump boto3 to >=1.36, re-verify a B2 upload works.

**Verify end-to-end after restarting the api container:**

```bash
# Run the backup once and watch for "Upload verified: N bytes":
docker compose exec api python /app/scripts/backup_postgres.py

# Confirm the object is in B2 (uses the same creds):
docker compose exec api python -c "
import boto3, os
s3 = boto3.client('s3', endpoint_url=os.environ['BACKUP_S3_ENDPOINT_URL'])
r = s3.list_objects_v2(Bucket=os.environ['BACKUP_S3_BUCKET'], Prefix='postgres/')
for o in r.get('Contents', []):
    print(o['Key'], o['Size'])
"
```

If the offsite upload fails, the script exits non-zero (so the
`db_backup_daily` DAG goes red and — once Telegram failure alerts are
wired — pings you) while the local copy is still safely written.

### B2 retention (expire old offsite backups)

Set a **Lifecycle Rule** on the bucket in the B2 UI (Buckets →
Lifecycle Settings) to keep, e.g., the last 30 days, then hide +
delete. The local copies rotate to the newest 3 (`BACKUP_LOCAL_KEEP`),
each older one only after its B2 copy is verified — so a B2 rule must
never expire an object younger than a week: rotation would find it missing
and upload the local file again before deleting it. At our backup size, even keeping a full
year on B2 costs well under $1/yr, so retention is about tidiness more
than cost. (2026-11-02: 148 dumps, 44 GB, the oldest from 2026-07-13 —
so no expiry rule is in effect.)

### Restore — full disaster recovery

The DB has been wiped or the host is gone. Recovery:

```bash
# 1. Fetch the most recent backup. Either:
#    a) From local disk if the host is intact (only the newest 3 are
#       local; older ones are in B2):
ls -t /opt/auspex/backups/betting_system-*.dump | head -1
#    b) From B2 if the host is gone (no aws CLI needed — use boto3 via
#       any machine with the B2 creds in env; download newest object):
python3 - <<'PY'
import boto3, os
s3 = boto3.client("s3", endpoint_url=os.environ["BACKUP_S3_ENDPOINT_URL"])
objs = [
    o
    for o in s3.list_objects_v2(Bucket=os.environ["BACKUP_S3_BUCKET"], Prefix="postgres/").get("Contents", [])
    if o["Key"].endswith(".dump")
]
newest = max(objs, key=lambda o: o["LastModified"])
print("downloading", newest["Key"], newest["Size"], "bytes")
s3.download_file(os.environ["BACKUP_S3_BUCKET"], newest["Key"], "/tmp/" + newest["Key"].split("/")[-1])
PY

# 2. If restoring to a NEW host, bring up just postgres first so we
#    can restore into it before everything else starts using it:
docker compose up -d postgres
sleep 5  # wait for postgres to accept connections

# 3. Restore. --clean --if-exists drops existing objects first so
#    a partial DB can be replaced cleanly. -j 4 parallelises restore.
docker compose exec -T postgres pg_restore \
    -U "$POSTGRES_USER" \
    -d "$POSTGRES_DB" \
    --clean --if-exists \
    -j 4 \
    < /tmp/betting_system-2026-11-02T020001Z.dump

# 4. Bring up the rest of the stack:
docker compose up -d

# 5. Smoke-test:
docker compose exec api curl -s http://localhost:8000/health
```

### Restore — single table / partial recovery

For "oh no, I just `TRUNCATE`d the wrong table" recovery:

```bash
# Restore JUST the affected table(s) into a temporary schema, then
# INSERT INTO the live tables what you need. -t restricts pg_restore.
docker compose exec -T postgres pg_restore \
    -U "$POSTGRES_USER" \
    -d "$POSTGRES_DB" \
    -t race_predictions \
    --data-only \
    < /opt/auspex/backups/betting_system-2026-11-02T020001Z.dump
```

### Test the restore quarterly

Backups you've never restored aren't backups. Quarterly:

```bash
# 1. Spin up a throwaway postgres container on a free port:
docker run --name pg-restore-test -e POSTGRES_PASSWORD=test \
    -p 5434:5432 -d postgres:16
sleep 5

# 2. Restore the latest backup into it:
docker exec -i pg-restore-test pg_restore -U postgres -d postgres \
    --clean --if-exists < /opt/auspex/backups/$(ls -t /opt/auspex/backups/*.dump | head -1 | xargs basename)

# 3. Sanity-check a couple tables:
docker exec pg-restore-test psql -U postgres -c \
    "SELECT (SELECT COUNT(*) FROM matches) AS matches,
            (SELECT COUNT(*) FROM odds) AS odds,
            (SELECT COUNT(*) FROM race_predictions) AS race_preds;"

# 4. Tear down:
docker rm -f pg-restore-test
```

If those counts roughly match prod, the backup is valid.

## Common operations

### Restart a service

```bash
docker compose restart api          # graceful restart
docker compose up -d --force-recreate api  # full recreate (picks up new .env / mount changes)
curl -sf http://127.0.0.1:8000/ready       # verify Postgres + Redis readiness (200 ok, 503 not_ready)
```

### Apply a new migration on prod

```bash
ssh auspex && cd /opt/auspex
git pull      # see "Manual git pull needs a token" below
docker compose cp services/data-ingestion/db/migrations/0XX_thing.sql postgres:/tmp/0XX.sql
docker compose exec -T postgres sh -c \
    'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /tmp/0XX.sql'
```

### Manual `git pull` on the VM needs a token

Since 2026-09-02 GitHub answers anonymous `git-upload-pack` POSTs from cloud
IP ranges with **401 even for public repos** (the ref advertisement still
returns 200, so `curl` looks fine while `git fetch` dies with "could not read
Username"). CI's `deploy_remote.sh` authenticates automatically with the
ephemeral `GITHUB_TOKEN`; a human pulling by hand needs a fine-grained PAT
(Contents: read). One-shot, nothing written to disk:

```bash
read -rs TOKEN    # paste the PAT; never echo it
git -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $(printf 'x-access-token:%s' "$TOKEN" | base64 -w0)" pull --ff-only
unset TOKEN
```

(A read-only deploy key would be cleaner but needs repo-admin on the org.)

### Roll back a model promotion

Each `promote_to_production` step backs up the prior model dir to
`/app/models/production-prev-<model>-<timestamp>`. To roll back:

```bash
docker compose exec -T api bash -c "
  cp -r /app/models/production-prev-nflml-20260604-013325/ensemble_nfl_ml \\
        /app/models/production/ensemble_nfl_ml
"
```

(Replace the timestamp + model name as appropriate.)

### Manually trigger an Airflow DAG

```bash
docker compose exec airflow-scheduler airflow dags trigger DAG_ID
```

### Drain the Redis recommendation queue

```bash
docker compose exec redis redis-cli LLEN recommendations:queue
docker compose exec redis redis-cli DEL recommendations:queue   # nuclear
```

### Enable / disable a sport for recs

Comment out the sport's `generate_recommendations_<sport>` task
dependency in `services/data-ingestion/dags/auspex_pipeline.py` and
restart the airflow scheduler:

```bash
docker compose restart airflow-scheduler
```

## Disk maintenance

The VM has one 75 GB root filesystem (4 GB of it a swapfile). On 2026-11-02 it
reached 95% used and `DiskSpaceLow` fired. Four growers had stacked up: 37 local
pg_dumps (14 GB — the rotation was by age only, and every ops wrapper takes a
backup, 21 of them that day), 7.4 GB of Airflow task logs (kept 30 days), a week
of untagged `:latest` leftovers among the docker images, and a 7.8 GB Prometheus
store (30 days, no size cap, swollen by an api label blow-up). Each now has a cap,
and the append-only `bet_decisions` ledger (added later, one row per candidate
per 15-minute tick) is capped the same way.

### Disk budget

Measured read-only on 2026-11-02 at ~23:40Z, after the one-off clean-up below.

| Grower | Now | Rate | Cap / guard | Steady state |
|---|---|---|---|---|
| Docker images (`/var/lib/containerd`; Docker 29 uses the containerd image store) | 12 GB | a deploy adds ~10-15 MB (consecutive deploys share ~4.4 GB of layers); a dependency change adds ~8 GB; re-pulling a `:latest` third-party image leaves the old one untagged (grafana: 2 GB) | daily `disk_maintenance` → `prune_docker_images`: keeps every image a container uses and the newest 3 deploys (the rollback target), removes the rest once 24 h old (`scripts/prune_docker_images.py`) | ~12-13 GB; ≤ ~22 GB while a dependency change is inside the newest 3 |
| Postgres volume | 6.6 GB (database 6.1 GB, WAL 0.2 GB with `max_wal_size` 1 GB) | the dump grew 334 → 390 MB in October (+17%) | none — it is the data. The headroom below is its runway | grows |
| Prometheus volume | 7.8 GB → ≤ 4 GiB once the deploy recreates Prometheus | ~55-60 MB/day healthy; ~700 MB/day on Oct 21-25 (the api labelled metrics with raw request paths; fixed 2026-11-02) | `--storage.tsdb.retention.time=30d` and `--storage.tsdb.retention.size=4GB` (whichever binds first; oldest blocks go first) | ~1.8 GB (30 days) |
| Airflow task logs (`services/data-ingestion/logs`) | 3.1 GB | ~200 MB/day (120-290), ~3,300 files/day, 96% `auspex_pipeline` | daily `disk_maintenance` → `prune_airflow_task_logs`: log files older than 14 days, rotated `*.log.N` included, then directories empty for an hour | ~3 GB (≤ 4 GB) |
| journald (`/var/log/journal`) | 4.0 GB | ~40 MB/day, mostly sshd brute-force noise | systemd's default cap: the smaller of 10% of the filesystem and 4 GB | 4 GB — or 1 GB with the optional drop-in below |
| Local pg_dumps (`/opt/auspex/backups/betting_system-*.dump`) | 1.1 GB (3 × ~380 MB) | one per backup run: daily 02:00, plus one per ops wrapper | `scripts/backup_postgres.py`: never the dump just written; the newest 3 (`BACKUP_LOCAL_KEEP`) and none past 7 days, each older one deleted only after its B2 copy is verified | ~1.2 GB, growing with the database |
| Other files in `backups/` | 0.75 GB: `odds_hist_cache/` 0.49 GB (the October odds backfill cache), audit CSVs and reversal archives 0.25 GB | a few MB to 60 MB per ops run | none: audit records are write-once and kept on purpose | grows with ops work |
| Container json logs | 0.15 GB | — | `max-size 50m` × `max-file 3` per container (17) | ≤ 2.5 GB |
| Grafana volume | 0.6 GB (plugins) | — | bounded | 0.6 GB |
| Models (`/opt/auspex/models`) | 0.5 GB | `modal-incoming/` +~18 MB per weekly retrain | none | +~1 GB/year |
| Swapfile, OS, `/usr`, `/boot`, other `/var` | ~7 GB | — | fixed | ~7 GB |
| Airflow metadata rows | inside Postgres | ~1,500 task runs/day | monthly `airflow_db_maintenance`: `airflow db clean` of rows older than 90 days | — |
| `bet_decisions` audit rows | inside Postgres | one row per refused/accepted candidate per 15-minute generator tick (unbounded writer) | daily `disk_maintenance` → `prune_bet_decisions`: `pass` rows older than 90 days are deleted in committed batches, `bet` rows are kept forever (`scripts/prune_bet_decisions.py`) | bounded pass rows + permanent bet audit |

Sizes are as `du -h` / `df -h` print them (G = GiB).

**Where the alerts fire, in `df -h /` terms.** The filesystem is 74.8G
(`df -B1` on 2026-11-03: size 80,290,492,416, used 45,670,158,336, avail
31,292,731,392 bytes); the 3.1G that is neither used nor available is ext4's
root-reserved space, so `Used` + `Avail` is only 71.7G. The alerts divide `node_filesystem_avail_bytes`
(which leaves out the reserved blocks) by the full size:

| Alert | Fires when | `df -h /` Used at that point |
|---|---|---|
| `DiskSpaceWarning` (warning, Telegram) | Avail < 20% of 74.8G = 15.0G, for 30m | ≈ 57G |
| `DiskSpaceLow` (critical, repeats every 15m) | Avail < 10% = 7.5G, for 15m | ≈ 64G |

Alertmanager mutes the warning while the critical fires. (2026-11-02 at the
incident: 68G used, 3.7G avail.)

**Totals.** Steady state ≈ 38G used (~53% in df's Use% column). The worst case — every
capped grower at its cap at once and a dependency change inside the newest 3
deploys — is ≈ 54G: only ≈ 3G under the ≈ 57G warning line. The journald drop-in
below (4G → 1G) brings that to ≈ 51G and ≈ 6G of margin, and is recommended for
that reason. The ≈ 19G between steady state and the warning line is Postgres's
runway; re-measure each quarter with the commands below.

### When DiskSpaceWarning or DiskSpaceLow fires

1. Find the grower (read-only):
   ```bash
   df -h /
   sudo du -xsh /var/lib/containerd /var/lib/docker/volumes /opt/auspex/backups \
       /opt/auspex/services/data-ingestion/logs /var/log/journal /opt/auspex/models /tmp
   docker system df
   ```
2. Check the guards ran: the `disk_maintenance` DAG (daily 05:15 UTC) and
   `db_backup_daily`. A backup run that exits 3 kept a dump whose B2 copy it
   could not verify; its task log names the file in an ERROR line, and
   "When db_backup_daily fails" above says what to do.
   ```bash
   docker compose exec -T airflow-scheduler airflow dags list-runs disk_maintenance -o json
   docker compose exec -T airflow-scheduler airflow dags list-runs db_backup_daily -o json
   ```
3. Clean up by hand only what a guard did not cover. These are the commands
   run on 2026-11-02; each is safe to repeat:
   - **Local dumps.** Normally just trigger `db_backup_daily`: its rotation
     verifies each older dump in B2 before deleting it. The blunt manual form,
     only once you have confirmed every dump is in B2:
     `ls -1t /opt/auspex/backups/betting_system-*.dump | tail -n +4 | xargs -r rm -v`
   - **Airflow task logs** older than 14 days. Simplest: trigger the guard,
     `docker compose exec -T airflow-scheduler airflow dags trigger disk_maintenance`.
     By hand, run it inside the scheduler: the log directories belong to the
     container's `airflow` user (uid 50000, mode 775), so the host's `auspex`
     user cannot delete there.
     `docker compose exec -T airflow-scheduler find /opt/airflow/logs -type f \( -name '*.log' -o -name '*.log.[0-9]*' \) -mtime +14 -delete`
   - **Docker images.** Preview the guarded prune, then apply it:
     ```bash
     docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.ghcr.yml \
         exec -T airflow-scheduler python /opt/auspex/scripts/prune_docker_images.py          # dry run
     docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.ghcr.yml \
         exec -T airflow-scheduler python /opt/auspex/scripts/prune_docker_images.py --apply
     ```
     Avoid `docker image prune -af --filter until=24h` (used on 2026-11-02)
     except in an emergency: with the containerd store `until` is the pull
     time, so it also deletes the previous deploys — the local rollback target —
     once they are a day old. GHCR still has every tag, so a rollback can re-pull.
   - **journald.** `sudo journalctl --vacuum-size=1G` frees ~3 GB at once; make
     it stick with the drop-in (recommended: it is most of the margin under the
     warning line in the worst case above):
     `sudo mkdir -p /etc/systemd/journald.conf.d && printf '[Journal]\nSystemMaxUse=1G\n' | sudo tee /etc/systemd/journald.conf.d/auspex-size.conf && sudo systemctl restart systemd-journald`
   - **Prometheus.** If the TSDB is the grower, look for a label blow-up in the
     Prometheus UI: `topk(10, count by (job, __name__) ({__name__=~".+"}))`.

> History: the audit-era hardening intended a host crontab for the image prune;
> the 2026-07-14 verification pass found no crontab entry on the VM (~10 GB of
> reclaimable layers had accumulated). It was replaced by the weekly
> `docker_maintenance` DAG, and on 2026-11-02 the image and log prunes moved to
> the daily `disk_maintenance` DAG (the weekly one keeps the build-cache and B2
> modal-artifact prunes).

Manual spot-checks:

```bash
df -h /                      # host disk
docker system df             # images / volumes / build-cache split
du -sh /opt/auspex/.git      # deploy-stash bloat (see backups note below)
```

> Backup files in `/opt/auspex/backups/` MUST stay gitignored (`/backups/*` in
> .gitignore). deploy_remote.sh auto-stashes untracked files before pulling —
> un-ignored dumps get silently stashed into `.git` on every deploy (found
> 2026-07-14: `.git` had grown to 811 MB and local dumps kept vanishing).

## MMA stale bouts

A stale bout is an MMA (UFC) `matches` row that is not `finished` and whose
kickoff is more than 96 hours old: the results sweep looks 3 days back, so the
pipeline no longer touches it. The `mma_stale_bout_cleanup` DAG (daily 07:40
UTC, one task, `clean_stale_mma_bouts`) runs
`scripts/mma_stale_bout_cleanup.py` in the api container. The tool's docstring
has every rule; this section is how to run and read it.

It makes two writes and nothing else:

- **DELETE** a `cancelled` row only on ESPN's own never-fought proof — the
  `DROPPED_FROM_CARD` / `espn_scoreboard` marker `fetch_upcoming` stamps once a
  finished card no longer lists the bout — and only when nothing suggests the
  bout was fought under another row. Its predictions, prices and feature rows
  go with it (the foreign keys cascade); all of them are archived first.
- **RETIRE** a duplicate of a finished bout that a settled rec still pins
  through its prediction: `status = 'cancelled'` plus `metadata.orphan_of =
  <the finished twin>` and `orphan_note` (the label soccer's retired forks
  carry). Nothing moves and no rec is rewritten.

Every other stale row is held and listed on every run: **KEEP** (expected for
ever: a bout that would be deleted but for a rec filed on it — `rec_home`; a
retired duplicate; an acknowledged row), **WAIT** (a write that waits for the
next backup) or **ANOMALY** (a person must look; the ERROR line carries the
remedy). It never touches a fighter (`teams`) row or a rec, never moves or
rewrites a prediction (a DELETE takes the deleted row's own predictions with
it, archived), and never takes a backup.

A rec on a cancelled row does not make it a keeper by itself. The grader voids
every open rec on a cancelled bout 72 h after kickoff, fought or not, so a
cancelled row without ESPN's dropped-from-card proof (a re-drawn slot no
finished card has spoken for, ESPN's own cancel, an operator's cancel) is an
ANOMALY with or without a rec: that is how a fought bout whose result missed
its row is noticed. `rec_home` needs the same proof and passes the same checks
as a DELETE; the rec's foreign key is the only reason the row stays. One
difference: a rec filed on another row through this row's prediction is
`rec_filed_elsewhere` only when nothing is filed on the row itself.

**The DAG is report-only until `APPLY_ENABLED` is flipped** (below): the daily
task is the tool's dry run. It writes nothing, and it still turns red (and
pages) while a row needs a person.

**The first run comes at deploy, not at 07:40.** A new DAG with a past
`start_date` and `catchup=False` gets its first run for the most recent 07:40
already gone, so the first dry run (and its two pages, while an anomaly stands)
starts minutes after the DAG is first parsed, at whatever hour that is. If it
lands while the same deploy is recreating the api container the task fails with
137 or docker's own exit 1; it is not retried, so re-trigger it ("Manually
trigger an Airflow DAG" above) or wait for 07:40. The same happens wherever the
DAG's row is new (a reset Airflow metadata database), with apply enabled too.

### Reading a run

The task log (Airflow UI → `mma_stale_bout_cleanup` → `clean_stale_mma_bouts`)
holds one line per stale row and a summary:

```
AS_OF 2026-11-28T07:40:03+00:00 stale_after_hours=96 twin_window_hours=72 mode=dry-run
ROW <match id> <home> v <away> <kickoff> <status> -> <DELETE|RETIRE|KEEP|WAIT|ANOMALY> <reason> [twin=<id>]
PLAN delete=7 retire=6 keep=1 acked=0 wait=0 anomaly=3
BACKUP ok: betting_system-2026-11-28T020002Z.dump, 5.7 h old, B2 copy verified (…)
ARCHIVE /app/backups/mma_stale_bout_cleanup_<stamp>_<pid>.jsonl.gz rows=53      (apply only)
DONE deleted=7 retired=6                                                        (apply only)
```

The same lines, any time, without writing anything (a READ ONLY transaction, no
file; like the daily run it sends a Telegram page when it exits non-zero). Keep
the `timeout 300`, as the DAG does: `docker compose exec -T` does not forward an
interrupt, so a Ctrl-C leaves the process running in the container.

```bash
docker compose exec -T api timeout 300 python /app/scripts/mma_stale_bout_cleanup.py
```

| Exit | Meaning | What to do |
|---|---|---|
| 0 | Done, or nothing to do | — |
| 1 | An error; a row that changed between the plan and the lock, or was busy (`busy / changed since plan`); a plan that could not be read (`reading the plan failed`); a refused guard or after-state gate. Everything was rolled back, except in the two cases whose line says otherwise: `COMMIT failed … the outcome is unknown`, and `committed, but the archive could not be renamed` (the writes ARE in, with no `DONE` line). | Read the ERROR line (`ROLLED BACK … nothing committed: …`). Busy / changed: nothing to do, the next run plans afresh. `reading the plan failed … lock timeout`: something held a table lock on `matches` (a migration, a VACUUM FULL, a wrapper's DDL) for more than 10 s; nothing to do once it is gone. A lost connection (`server closed the connection`, a `ROLLBACK itself failed` line): nothing was committed and the archive is renamed `.rolledback`. A gate or guard (`the after-state does not hold`, `rows that do not cascade reference the delete set`, `the foreign-key catalog is not one this tool was reviewed for`): a schema or a writer this tool does not know: do not force it; pause the DAG and review. `COMMIT failed … the outcome is unknown`: see the `.pending` archive below. `committed, but the archive could not be renamed`: the run committed. The archive is the reversal record, under the `.pending` name the line gives or already under its final name: fix the backup directory (read-only, permissions) and drop the `.pending` suffix by hand. An unusable ack list (`the ack list is unusable`): fix `scripts/data/mma_stale_bout_acks.csv`. |
| 2 | Over a cap (`OVER CAP …`), or an unusable request (`REFUSED (exit 2): …`: a mistyped flag, `--stale-after-hours` under 96, a bad `--as-of`, no database url). Nothing was written, not even the writes under the cap. | Over a cap: review the plan, then the one-off below. The DAG passes no flag but `--apply`, so an unusable request only comes from a manual run. |
| 3 | Anomalies are held. In apply mode the safe writes were committed first. | Each `ROW … -> ANOMALY <reason> — <remedy>` line says what to do; resolve it or acknowledge it (the ack list below). It exits 3 every day until then. |
| 4 | The backup precondition failed (`BACKUP refused: …`). Nothing was written. Only with `--apply` and a write planned: the dry run (the report-only DAG) logs `BACKUP would refuse: …` at WARNING and still exits 0 or 3 (or 2, over a cap, before it looks at the backup). | The tool wants the newest dump of the database in `/app/backups` that B2 holds with the same size (a dump still uploading is skipped; without `BACKUP_S3_BUCKET` the newest local dump), at most 30 h old. Fix `db_backup_daily` ("When db_backup_daily fails" above); the next run goes through. No flag skips this check. |

Codes that are not the tool's: **124** — `timeout 300` fired inside the
container. The tool bounds its B2 call at 60 s and, in the plan's read as in
the write, every lock wait at 10 s and every statement at 60 s, and each of
those ends inside the tool (exit 4 or 1 with its page; in a dry run the B2
bound ends as the `BACKUP would refuse` WARNING): so 124 means something else
is stuck. A run without a `DONE` line has almost always committed nothing, but
one stopped between COMMIT and `DONE` has: look at the archive's suffix (below)
and, for a `.pending` one, at the rows it lists;
**137** — the api container was restarted or killed mid-run (a deploy, the
Sunday retrain's reload); **1 with no tool output** — `docker compose exec`
itself failed (the api container is not running). For 124 and 137, look in
`/opt/auspex/backups` for an archive still named `*.jsonl.gz.pending`.

**Both pages need `ENABLE_TELEGRAM_NOTIFICATIONS=true`.** The tool sends its own
plain-text page from the api container on any non-zero exit (for exit 3: the
PLAN line and every anomaly with its remedy and how long it has been held,
newest first); Airflow's `notify_failure` sends the red-task alert from the
scheduler. With the variable off the tool logs `Telegram is disabled … page not
sent` at WARNING and the red task in the UI is the only signal.

### Check it ran

A DAG that fails to import raises no alert, and a paused one reports nothing:

```bash
docker compose exec -T airflow-scheduler airflow dags list-import-errors -o json   # want: []
docker compose exec -T airflow-scheduler airflow dags details mma_stale_bout_cleanup -o json   # want: "is_paused": "False" (a string, as Airflow 3.3 prints it)
docker compose exec -T airflow-scheduler airflow dags list-runs mma_stale_bout_cleanup -o json
```

To pause and unpause it (the steps below that say to pause the DAG). The table
each command prints shows the state **before** the change, so re-read `dags
details` afterwards: `"is_paused": "True"` once paused, `"False"` once unpaused.

```bash
docker compose exec -T airflow-scheduler airflow dags pause -y mma_stale_bout_cleanup
docker compose exec -T airflow-scheduler airflow dags unpause -y mma_stale_bout_cleanup
```

### Resolving an anomaly

The ERROR line of each anomaly ends with what to do, worded for that row (the
page carries the same sentence). What the sentences rely on:

- **`redrawn_unproven`, `scheduled_no_result`: backfill the card.** The sentence
  names the days to pass: `backfill_results.py --sport mma --dates <day
  before>,<kickoff's UTC date>`. ESPN files a card under its US date, so a bout
  at 01:00 UTC on the 8th is on the 7th's card; the kickoff's UTC date alone is
  often the wrong day. A dry run that prints `results=0` read no card at all:
  wrong days, not an unchanged row — do not acknowledge the row on that. After
  an apply, recompute the fighters' features as the MMA wrapper does:
  `docker compose exec -T api python /app/scripts/compute_features_mma.py
  --all-finished --force`. Only when the card was read and the row still does
  not change is it a row to review and acknowledge.
- **`open_rec`** is never acknowledged, and the sentence depends on the row:
  a pending rec on a duplicate of a finished bout with both scores is
  `repair_stranded_recs.py --sport mma`'s; a rec on a `scheduled` row with no
  result anywhere needs the card backfilled first (the result settles it; a
  bout the card drops is cancelled and the grader voids the rec) —
  `repair_stranded_recs.py` plans nothing for it and refuses `--void-no-twin`
  for MMA; anything else (a `placed` rec, which is set back to `pending` first;
  a twin with no winner; a card that proves nothing) needs a reviewed manual
  settle or void.
- **`unpinned_duplicate`** goes through `repair_fixture_orphans.py --sport mma`,
  pinned to exactly that row. **Never run that tool's MMA `--apply` without a
  reviewed `--expect-rows` list** (it refuses one since 2026-11-28): it reads
  no metadata, and its plan deletes every stale row without a finished twin —
  the rows this job holds for a person among them (an unproven re-drawn slot
  was a FOUGHT bout on 2026-11-07).
- The page shows the first 8 characters of a row's id; the full id an ack needs
  is on the row's `ROW` line in the task log, or in a dry run.

### The ack list

`scripts/data/mma_stale_bout_acks.csv` (columns `match_id,reason,evidence`; `#`
lines are comments; UTF-8 — a file saved in another encoding stops the run).
An ANOMALY a person has reviewed and decided to leave as it is goes here, with
the reason exactly as the ROW line prints it and what was checked. `scripts/`
is bind-mounted, but the commit takes effect only with the first run after it
is deployed: the VM pulls only once CI is green. Check that it has landed
before you rely on it: `grep <match id>
/opt/auspex/scripts/data/mma_stale_bout_acks.csv` on the VM, or a hand dry run
(above) that prints the row as `KEEP acked`. The row is then `KEEP acked` and
no longer exits 3. A row that later classifies otherwise is reported again and
its ack is logged as `STALE ACK …` (WARNING) until its line is corrected or
removed. `open_rec` can never be listed, and a malformed file stops the run
(exit 1) before it reads the database. CI loads the committed file the way the
daily run does, so a malformed list fails CI and never deploys; a list with
rows is fine.

The same list **holds a write**: a row the tool plans to DELETE or RETIRE that
a person wants kept is listed under the reason its ROW line prints
(`dropped_from_card` or `pinned_duplicate`) and is `KEEP acked` from the next
run on. That is what keeps a row whose delete or label was reversed by hand
(below). **A listed row is never written, whatever reason it is listed
under**: a row the tool would write that is listed under another reason is
`ANOMALY ack_mismatch` (exit 3, and a page, every day), and its remedy names
the reason to list it under: correct the line to keep the row, or remove it
to let the write go ahead. The same happens to an acknowledged anomaly that
later turns into a write (ESPN's proof lands on a row acked as
`redrawn_unproven`, say): it is held and reported until its line is corrected
or removed. The list never makes the tool write a row it would not write on
its own, but a held write does not count toward a cap (next section).

### Over a cap

Caps: 6 deletes per card (`metadata.dropped_from_event`: a card emptied by an
upstream fault trips it, a backlog across cards does not), 20 deletes and 8
retires per run. Over any, nothing of either kind is written. **A held row
does not count toward a cap**: hold rows of an over-cap plan (the ack list,
above) and what is left, once within the caps, is written by the next
scheduled apply, with no hand run and no page. So review the whole plan before
holding any of it (or pause the DAG until you have). After reviewing the plan,
run once by hand with the cap raised to the reviewed counts:

```bash
docker compose exec -T api timeout 300 python /app/scripts/mma_stale_bout_cleanup.py     # the plan
docker compose exec -T api timeout 300 python /app/scripts/mma_stale_bout_cleanup.py --apply \
    --max-deletes-per-card <N> --max-deletes <N> --max-retires <N>
```

### Enable apply

1. Read the plan of the daily dry run (or run it by hand, above). The ROW lines
   are exactly what an apply would write. Check the run's `BACKUP ok: …` line
   too: `BACKUP would refuse: …` there means the first apply will exit 4.
2. Flip `APPLY_ENABLED = True` in
   `services/data-ingestion/dags/mma_stale_bout_cleanup.py` and
   `COMMITTED_APPLY_ENABLED = True` in
   `services/data-ingestion/tests/unit/test_mma_stale_bout_cleanup_dag.py` in
   one commit (two lines; either alone fails CI and nothing deploys), and
   push. The DAG folder is bind-mounted: once the deploy has pulled the commit,
   the dag-processor picks the change up within about 5 minutes and the next
   07:40 run applies.
3. To stop it: flip both lines back (or revert that commit), or pause the DAG
   (it has its own pause, unlike a pipeline task).

A first apply can also be run by hand (`timeout 300 … --apply`, same defaults)
before the flip. Either way a write needs the backup precondition above, and a
row that changed after the accepted dump was taken waits one more night (`WAIT
backup_soak`): a bout cancelled or stamped today is deleted tomorrow.

### The archive, and reversing a run

Every writing run leaves one small file,
`/opt/auspex/backups/mma_stale_bout_cleanup_<UTC stamp>_<pid>.jsonl.gz` (gzip
JSON lines, written and fsynced before the first write). Its suffix says what
happened:

| File | Meaning |
|---|---|
| `….jsonl.gz` | Committed: everything it lists was written. |
| `….jsonl.gz.rolledback` | The run rolled back after writing the archive (a refused guard or gate, or the connection lost before COMMIT was sent): nothing it lists was written. Safe to delete. |
| `….jsonl.gz.pending` | The run died around the COMMIT (killed, or the connection lost as COMMIT was sent): outcome unknown. Or the run committed and only the rename failed (the log and the page say `committed, but the archive could not be renamed`): everything it lists was written. When no line says which, check whether its `matches` ids still exist (deleted rows) or carry `orphan_of` (retired rows). |

Lines are in re-insert order: first each written `matches` row (`action`,
`reason`, `twin_id`, price counts and the full row as it was), then, for the
deleted rows, every row of every table the foreign-key catalog shows cascading
from `matches(id)` (`table`, `via`, `row`). To reverse — prod writes, so with a
verified backup and operator approval, as any other:

1. **Pause `mma_stale_bout_cleanup` first** (or flip both lines of "Enable
   apply" back and wait for the deploy). A restored row is exactly the row the
   tool wrote: the next apply deletes a re-inserted row again at once, and
   labels an un-retired one again after one night of backup soak.
2. A **DELETE**: re-insert, in file order, the `matches` lines whose `action`
   is `DELETE` and every line without an `action` (the rows below them); skip
   the `RETIRE` lines, which are step 3. Every row keeps its own id (`<table>`
   is the line's `table`, `<row json>` its `row`):
   `INSERT INTO <table> SELECT * FROM jsonb_populate_record(NULL::<table>,
   $row$<row json>$row$::jsonb)`. The dollar quoting is needed: a row holding
   a single quote (a venue, a bookmaker) ends a `'...'` literal early, and psql
   then swallows the statements after it. The `matches` row needs both fighter
   (`teams`) rows. This tool never deletes one, but
   `scripts/ops/mma_orphan_cleanup.sh` deletes bout-less fighter rows: if a
   fighter of the row is gone, re-insert that `teams` row first, from that
   wrapper's own archive (`mma_orphan_cleanup_apply_<stamp>.jsonl.gz`, same
   directory).
3. A **RETIRE** (the `matches` lines whose `action` is `RETIRE`): `UPDATE
   matches SET status = '<the archived row's status>', metadata = metadata -
   'orphan_of' - 'orphan_note' WHERE id = '<id>'`.

   Write the statements of steps 2 and 3 to ONE file, each ending in `;`, one
   per archive line (through a shell heredoc only as `<<'SQLEOF'`: unquoted, the
   shell eats the `$row$`), and run it as one transaction that stops at the
   first error (without the two flags psql goes on past an error, commits the
   rest and still exits 0):

   ```bash
   docker compose cp /tmp/reverse.sql postgres:/tmp/reverse.sql
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 --single-transaction -f /tmp/reverse.sql'; echo "exit $?"
   ```

   Want `exit 0` and one `INSERT 0 1` or `UPDATE 1` per archive line. Exit 3:
   an error, and nothing was written. An `UPDATE 0` is not an error to psql:
   the retired row is no longer there.
4. **To keep the row**, add it to the ack list (above) under the reason the run
   wrote it for — `dropped_from_card` for a reversed DELETE, `pinned_duplicate`
   for a reversed RETIRE, with the evidence; commit that, and see the row in
   the VM's copy of the file (above), before unpausing. Without the ack the
   reversal lasts until the next run. Listed under another reason the row is
   still never written, but it is `ANOMALY ack_mismatch` (exit 3) until the
   reason is corrected.

The dump the run accepted (the `BACKUP ok` line names it) holds each written
`matches` row as it was. A child row (a prediction, a price, a feature row)
added to a bout after that dump was taken is in the archive only: the soak
compares the bout's own `updated_at` with the dump, not its children's.

### With the MMA ops wrappers

Three wrappers refuse to start while any `/app/scripts/*.py … --apply` runs in
the api container: `mma_orphan_cleanup.sh`, `mma_identity_cleanup.sh` and
`settle_mma_held_rows.sh`. Started in the seconds the daily apply runs, they
abort at their step 0, before their backup: just run them again.

**`merge_mma_fighters.sh` and `repair_stranded_recs_mma.sh` have no such
check**, and they wrap the tools this job's own remedies name
(`pair_row_nearby`, `possible_second_spelling`, `open_rec`,
`unpinned_duplicate`); nor does a tool run directly (`backfill_results.py`,
`repair_fixture_orphans.py`). And no wrapper is guarded the other way round.
So before any of them — and before every wrapper that pins a plan (dry run,
then an apply pinned to it) — **pause `mma_stale_bout_cleanup`** so it cannot
write under them or between the two steps, and unpause it afterwards. A
collision is not silent (their pinned plans and this job's row guards refuse a
row that changed), but it costs a failed run.

### Known limits and the open follow-up

- A re-drawn bout ESPN lists again in the other fighter order or at a moved
  kickoff, under the same id or a new one, still forks a new row; the released
  row then shows up here as `pair_row_nearby` or `unpinned_duplicate`.
- **The same fork, when ESPN then lists the final the released row's way
  round (`results_refused`)**: no row takes the result. The MMA step of
  `fetch_results` (`auspex_pipeline`) exits 3 on every 15-minute run while the
  card is inside the results sweep's 3-day look-back, so the task is red.
  `fetch_results` keeps that DAG's default `retries=1`: each tick runs every
  sport's results sweep twice and sends one page. The other sports' results are
  still committed, and the grader still runs (after the retry). The task log
  says `Refusing the mma result for … row <id> at that slot is 'cancelled' on
  purpose …` and `… fight-card result(s) ESPN reports final for a row cancelled
  on purpose`; a final for a duplicate retired by label, or for a bout cancelled
  by hand, is refused the same way.
  What to do: the ERROR line names the row and the remedy. Here it is one bout
  on two rows, and a person removes one of them (a reviewed prod write:
  `merge_mma_fighters.py` folds only into a finished row, and neither is). Once
  the fork no longer holds the listing, the next sweep re-opens the released row
  and records the result itself; after the look-back, `backfill_results.py
  --sport mma --dates <the card's day>` does. Left alone, the pages stop when
  the card leaves the look-back, and once the rows are stale the daily clean-up
  reports both: the released row as `pair_row_nearby`, the fork as
  `scheduled_no_result`. The backfill that second remedy names is refused the
  same way (`identity_refused`) until one row is gone, so do not acknowledge the
  row on it.
- **ESPN's own CANCELED or POSTPONED listing of a re-drawn pairing is not taken
  as proof.** The finished card still names the two fighters, so the released
  row is not stamped as dropped: every results sweep of that card logs `… a
  result missed its row: … or ESPN lists the bout without a result. Not stamped
  as dropped.` at ERROR and exits 0 (it is not counted), and the daily clean-up
  reports the row as `redrawn_unproven`. The backfill its remedy names changes
  nothing, so it is reported every day until a person acks it.
- ESPN's own `STATUS_CANCELED` on a bout is not taken as delete proof
  (`cancel_unproven`): review, then ack. That holds with a rec filed on the
  row too: a cancelled bout that had a rec needs the ack just the same.
- A `matches` row with no league has no sport and is never read (the tool
  reads MMA rows); one with no status is reported (`stale_unknown_status`),
  one with no `updated_at` is never written (`no_updated_at`). Nothing in the
  pipeline writes any of the three.
- **Prices left on two retired duplicates (deferred).** The finished twins
  `7fe2017a` (Magny v Brahimaj, 2026-08-15) and `8ebfa6d4` (Nzechukwu v Gaziev,
  2026-08-22) hold no odds; their duplicates `84cdc8e7` (14 odds, 181
  snapshots) and `dabf8a64` (8 odds, 12 snapshots) keep them once retired (the
  tool logs `prices_only_on_duplicate` when it retires such a row). Moving the
  pre-kickoff prices onto the twins is a reviewed operator job, not this
  tool's: until it is done, training reads no odds for those two bouts and the
  CLV view finds no closing price for their two void recs.

## GitHub costs

The repo is **public**: GitHub Actions minutes and GHCR image storage are free.
If it is ever flipped private, both start billing (Actions per-minute after the
free tier, GHCR per-GB) — CI builds 3 images per merge, so revisit the CI
matrix and image retention before going private.

## Modal training (serverless retraining)

> **Doing the cutover?** Follow the explicit step-by-step runbook in
> [`docs/MODAL_CUTOVER.md`](docs/MODAL_CUTOVER.md) — B2-key rotation, Modal
> secret creation, token wiring, smoke → shadow → cut over, and rollback, with
> every command. This section is the summary.

Model training can run on the VM (in the api container) or on **Modal** (13
bundles in parallel, each its own container). The switch is one Airflow Variable
— nothing is hardcoded, and the VM path stays as a fallback.

| | VM backend (default) | Modal backend |
|---|---|---|
| Flag | `training_backend=vm` | `training_backend=modal` |
| Where | api container, ~90 min sequential | Modal, ~90 s parallel, ~1¢/run |
| Code | `retrain_models` DAG `train_<sport>` tasks | `modal_train/train_modal.py` (13 named fns) |

**Flip the backend (live, no deploy):**
```bash
docker compose exec -T airflow-scheduler airflow variables set training_backend modal
# roll back instantly:
docker compose exec -T airflow-scheduler airflow variables set training_backend vm
```
The scheduler re-parses within ~30 s; the DAG graph shows only the active path.

**One-time setup before the first Modal run:**
1. **Rotate the B2 app key** (the trial shared one in chat). Create a fresh
   bucket-scoped B2 application key; put it in the VM `.env` (`AWS_ACCESS_KEY_ID`
   / `AWS_SECRET_ACCESS_KEY`) AND the Modal secret below; revoke the old key.
2. **Create the Modal secrets** (from your own values, run locally with the
   Modal CLI authed):
   ```bash
   modal secret create auspex-b2 \
     AWS_ACCESS_KEY_ID=<b2-keyID> AWS_SECRET_ACCESS_KEY=<b2-appKey> \
     BACKUP_S3_BUCKET=<bucket> BACKUP_S3_ENDPOINT_URL=<https://s3.<region>.backblazeb2.com>
   modal secret create auspex-telegram \
     TELEGRAM_BOT_TOKEN=<token> TELEGRAM_CHAT_ID=<chat> ENABLE_TELEGRAM_NOTIFICATIONS=true
   ```
3. **Set `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`** in the VM `.env` (read by the
   airflow-scheduler for the `modal_trigger` task) and recreate the scheduler.

**Staged rollout (do not skip):**
1. **Smoke one bundle** (from a repo checkout with the Modal CLI authed):
   `modal run modal_train/train_modal.py --run-id smoke1 --bundles soccer_match_result`
   — confirm `soccer_match_result_training` is its own Modal function, served
   Brier ≈ 0.594–0.596, artifacts under `modal-train/smoke1/`.
2. **Shadow a full run** (gate + report, NO swap): trigger all 13, then on the VM
   `docker compose exec -T api python /app/scripts/pull_modal_artifacts.py --run-id <id> --shadow`
   and eyeball `promote_decisions.json` vs live Brier from `monitor_models.py`.
   This seeds the incumbent `held_out_metrics.json` sidecars.
3. **Cut over** one real Sunday run behind `training_backend=modal`; verify the
   api reloaded, recs still generate, and `production-prev-<stamp>` exists.
4. Bake ~1 month with the VM fallback retained; then delete `modal_trial/` + its
   Modal volumes (`modal volume rm auspex-trial-data --yes`, `auspex-trial-models`).

**The promote-gate.** `scripts/pull_modal_artifacts.py` only stages a bundle if
its served held-out Brier ≤ the incumbent's + 0.009 (the noise floor). Rejected
bundles keep their current production model (never enter staging). Decisions land
in `/app/models/staging/promote_decisions.json`. **Force-promote** a rejected
bundle: delete the incumbent sidecar
(`rm /app/models/production/<ensemble_name>/held_out_metrics.json`) so the next
run treats it as un-gated (promote-to-seed), or copy the bundle's tree from
`/app/models/modal-incoming/<run_id>/<bundle>/` into `/app/models/staging/`
manually and re-run swap.

**B2 layout:** dump in at `postgres/<db>-<ISO>.dump`; artifacts out at
`modal-train/<run_id>/<bundle>/…`. A prep step caches the dump in a Modal volume
so each run pulls it once (not 13×). `modal-train/` artifacts are pruned
automatically by the weekly `docker_maintenance` DAG (`prune_b2_modal_artifacts`
task, deletes >14 days). Run it by hand anytime:
```bash
dc exec -T api python /app/scripts/prune_modal_artifacts.py --days 14 --dry-run
dc exec -T api python /app/scripts/prune_modal_artifacts.py --days 14
```
(A direct version-aware prune, not an S3 lifecycle rule — B2's versioned buckets
reject a plain `Expiration.Days` rule.)

**Rollback:** flip `training_backend=vm` (training returns to the VM with zero
code change), and `production-prev-<stamp>` in `/app/models/` restores the prior
models (stop api → restore dir → start api).
