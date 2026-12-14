#!/usr/bin/env bash
# Run once in Google Cloud Shell as an administrator of the existing project.
set -euo pipefail
project=harrisonaix-chatbot
region=northamerica-northeast2
service=dock-check
pool=dock-check-gh
account=dock-check-deploy
email="$account@$project.iam.gserviceaccount.com"
repo=VivekGrovr/toronto-bike-dock-forecast
repo_id=1487675887
owner_id=183351385
export CLOUDSDK_CORE_PROJECT="$project"
number=$(gcloud projects describe "$project" --format='value(projectNumber)')
[[ "$number" =~ ^[0-9]+$ ]]
runtime=$(gcloud run services describe "$service" --region="$region" \
  --format='value(spec.template.spec.serviceAccountName)')
runtime=${runtime:-$number-compute@developer.gserviceaccount.com}
echo "Existing service: $service in $project/$region. Runtime identity: $runtime"
echo "Only use a dedicated dock-check-gh pool and dock-check-deploy account."
gcloud services enable iam.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com artifactregistry.googleapis.com run.googleapis.com
if ! gcloud artifacts repositories describe "$service" --location="$region" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$service" --location="$region" --repository-format=docker
fi
if ! gcloud iam service-accounts describe "$email" >/dev/null 2>&1; then
  gcloud iam service-accounts create "$account" --display-name="Deploy Dock Check from GitHub"
fi
if ! gcloud iam workload-identity-pools describe "$pool" --location=global >/dev/null 2>&1; then
  gcloud iam workload-identity-pools create "$pool" --location=global --display-name="Dock Check GitHub"
fi
providers=$(gcloud iam workload-identity-pools providers list --location=global \
  --workload-identity-pool="$pool" --format='value(name)')
if [[ -n "$providers" && "$providers" != "projects/$number/locations/global/workloadIdentityPools/$pool/providers/github" ]]; then
  echo "Unexpected provider in $pool. Use a dedicated pool." >&2
  exit 1
fi
verb=create-oidc
if [[ -n "$providers" ]]; then verb=update-oidc; fi
condition="assertion.repository_id=='$repo_id' && assertion.repository_owner_id=='$owner_id' && assertion.ref=='refs/heads/main' && assertion.workflow_ref=='$repo/.github/workflows/cloud-run.yml@refs/heads/main' && assertion.event_name in ['push','workflow_dispatch']"
gcloud iam workload-identity-pools providers "$verb" github \
  --location=global --workload-identity-pool="$pool" \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping='google.subject=assertion.sub,attribute.repository_id=assertion.repository_id' \
  --attribute-condition="$condition"
gcloud iam service-accounts add-iam-policy-binding "$email" \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$number/locations/global/workloadIdentityPools/$pool/attribute.repository_id/$repo_id"
member="serviceAccount:$email"
gcloud artifacts repositories add-iam-policy-binding "$service" --location="$region" \
  --member="$member" --role=roles/artifactregistry.writer
gcloud run services add-iam-policy-binding "$service" --region="$region" \
  --member="$member" --role=roles/run.developer
gcloud iam service-accounts add-iam-policy-binding "$runtime" \
  --member="$member" --role=roles/iam.serviceAccountUser
echo "GitHub Actions repository variable: GCP_PROJECT_NUMBER=$number"
