#!/usr/bin/env bash
# One-time Google Cloud setup for AME. Run from the repo root in Cloud Shell or with gcloud logged in.
#   PROJECT_ID=your-project REGION=us-west1 ./deploy/setup_gcp.sh
# Afterwards add secrets:  printf '%s' "$KEY" | gcloud secrets versions add ODDS_API_KEY --data-file=-
set -euo pipefail
: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-west1}"
DATASET="${DATASET:-ame}"
SA="ame-runner@${PROJECT_ID}.iam.gserviceaccount.com"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/ame/ame:latest"
TZ="America/Los_Angeles"

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com cloudscheduler.googleapis.com bigquery.googleapis.com \
  secretmanager.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com sheets.googleapis.com

gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create ame-runner --display-name "AME pipeline runner"
# A new service account takes up to ~60 s to be visible to IAM: retry each binding.
for role in roles/bigquery.dataEditor roles/bigquery.jobUser roles/secretmanager.secretAccessor roles/run.invoker; do
  for attempt in 1 2 3 4 5 6; do
    if gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$SA" --role "$role" \
         --condition=None --quiet >/dev/null 2>&1; then
      break
    fi
    [ "$attempt" = 6 ] && { echo "Could not grant $role to $SA"; exit 1; }
    echo "Waiting for the service account to be ready ($role, try $attempt)..."; sleep 15
  done
done

bq --location=US mk -d --if_exists=true "${PROJECT_ID}:${DATASET}" || true

for s in ODDS_API_KEY ANTHROPIC_API_KEY; do
  gcloud secrets describe "$s" >/dev/null 2>&1 || gcloud secrets create "$s" --replication-policy=automatic
done

gcloud artifacts repositories describe ame --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create ame --repository-format=docker --location "$REGION"
gcloud builds submit --tag "$IMAGE" .

ENVS="AME_STORAGE=bigquery,AME_GCP_PROJECT=${PROJECT_ID},AME_BQ_DATASET=${DATASET},AME_SHEET_ID=${AME_SHEET_ID:-}"
SECRETS="ODDS_API_KEY=ODDS_API_KEY:latest,ANTHROPIC_API_KEY=ANTHROPIC_API_KEY:latest"
for job in cycle nightly; do
  gcloud run jobs deploy "ame-${job}" --image "$IMAGE" --region "$REGION" --service-account "$SA" \
    --args "$job" --set-env-vars "$ENVS" --set-secrets "$SECRETS" --max-retries 1 --task-timeout 900s
  # NFL: same image and tables, `--sport nfl`.
  gcloud run jobs deploy "ame-nfl-${job}" --image "$IMAGE" --region "$REGION" --service-account "$SA" \
    --args="--sport,nfl,${job}" --set-env-vars "$ENVS" --set-secrets "$SECRETS" --max-retries 1 --task-timeout 1800s
done
# Creates tables and adds new columns (safe to run again).
gcloud run jobs execute ame-cycle --region "$REGION" --args init --wait || true

schedule() {  # name, cron, job
  local uri="https://run.googleapis.com/v2/projects/${PROJECT_ID}/locations/${REGION}/jobs/$3:run"
  gcloud scheduler jobs describe "$1" --location "$REGION" >/dev/null 2>&1 && \
    gcloud scheduler jobs delete "$1" --location "$REGION" --quiet
  gcloud scheduler jobs create http "$1" --location "$REGION" --schedule "$2" --time-zone "$TZ" \
    --uri "$uri" --http-method POST --oauth-service-account-email "$SA"
}
# Box 8 of the design, Pacific time. Each cycle = collect + news + predict + sheet sync.
schedule ame-0648 "48 6 * * *"  ame-cycle
schedule ame-0818 "18 8 * * *"  ame-cycle
schedule ame-1118 "18 11 * * *" ame-cycle   # feeds the 11:30 Primary Report
schedule ame-1418 "18 14 * * *" ame-cycle   # NBA reassessment
schedule ame-1550 "50 15 * * *" ame-cycle   # pre-tip / closing line
schedule ame-1618 "18 16 * * *" ame-cycle
schedule ame-1650 "50 16 * * *" ame-cycle   # pre-tip / closing line
schedule ame-1818 "18 18 * * *" ame-cycle
schedule ame-1850 "50 18 * * *" ame-cycle   # pre-tip / closing line
schedule ame-nightly "15 2 * * *" ame-nightly

# NFL, every day. The job reads ESPN and Polymarket each time, but it pulls The Odds API only
# on game days: on the morning run, or when a game kicks off within 45 minutes.
schedule ame-nfl-0700 "0 7 * * *"   ame-nfl-cycle   # game-day morning
schedule ame-nfl-0950 "50 9 * * *"  ame-nfl-cycle   # before 10:00 kickoffs
schedule ame-nfl-1255 "55 12 * * *" ame-nfl-cycle   # before 13:05 kickoffs
schedule ame-nfl-1315 "15 13 * * *" ame-nfl-cycle   # before 13:25 kickoffs
schedule ame-nfl-1650 "50 16 * * *" ame-nfl-cycle   # before 17:00-17:20 night games
schedule ame-nfl-nightly "30 2 * * *" ame-nfl-nightly

echo "Done. Share the Google Sheet with ${SA} as Editor."
