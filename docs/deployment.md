# Deploy Dock Check from GitHub

[Live app](https://dock-check-6obyxaboxa-pd.a.run.app/) · [St. George replay](https://dock-check-6obyxaboxa-pd.a.run.app/?replay=1&station=7002) · [GitHub Actions](https://github.com/VivekGrovr/toronto-bike-dock-forecast/actions)

## Connect the existing service once

1. The Google Cloud project administrator should review [setup-cloud.sh](../deploy/setup-cloud.sh) and download it from this branch. In [Cloud Shell](https://console.cloud.google.com/cloudshell/editor?project=harrisonaix-chatbot), use **Upload** to put the file in the home directory. Run `bash ~/setup-cloud.sh`. It targets the existing `dock-check` service in `harrisonaix-chatbot`, region `northamerica-northeast2`. It does not deploy a revision. Use dedicated names for the new pool and deployer. If these already exist, verify ownership and permissions before running. Review the runtime account's permissions since deployed code inherits them.
2. Copy the printed project **number** into [Actions repository variables](https://github.com/VivekGrovr/toronto-bike-dock-forecast/settings/variables/actions) as `GCP_PROJECT_NUMBER`. No service-account key is needed. Allow several minutes for IAM changes to propagate.
3. Verify that Cloud Run routes 100% of traffic to the latest revision and that another build trigger is not deploying the same service. Merge the reviewed workflow into `main` after CI passes. If it was already merged, select **Dock Check CI and Cloud Run → Run workflow → main** in Actions.
4. Confirm that the job summary lists the previous revision and the verified commit. Open the live app and replay above. Check that the replay shows a St. George warning and an alternative. The replay uses a fixed snapshot, so it works even if the live station feed is unavailable.

The setup enables required APIs, creates a regional Docker repository, and grants a dedicated deployment account write access to that repository, developer access on this Cloud Run service and permission to act as its runtime identity. [Workload Identity Federation](https://cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines) limits sign-in to this repository ID and owner ID, the deployment workflow on `main`, and push or manual events. Protect `main` with reviewed pull requests, especially for workflow changes. GitHub Actions usage and image storage can incur charges.

## What happens after setup

- A pull request to `main` runs pytest, builds the Docker image and checks the model and replay locally. It has no deploy job access.
- Each push or merge to `main` runs tests, builds the image and smoke-tests it before authentication. GitHub publishes the image under the commit SHA, deploys its immutable digest, checks traffic and verifies the public endpoints. A stale run skips the service update when a newer commit is already on `main`.
- The workflow changes only the image of the existing service. It leaves public access, minimum instances, environment variables and URLs in place. It stops on pinned or split traffic. It neither retrains the model nor rebuilds an Android APK. To ship new weights, include the reviewed `artifacts/dock_risk.joblib` and matching metrics in the merge.
- CI failure prevents a deployment. A failed public check **after** a revision is serving requires investigation and may require rollback. The health check verifies the loaded model. The replay check verifies the 24-minute prediction and an alternative station. Neither guarantees live feed freshness.

## Rollback

Revert the problematic change through a reviewed pull request. For immediate recovery, a project operator can pin traffic to the previous known-good revision from the job summary. Replace `PREVIOUS_REVISION` with its actual name.

```bash
gcloud run services update-traffic dock-check --project=harrisonaix-chatbot \
  --region=northamerica-northeast2 --to-revisions=PREVIOUS_REVISION=100
```

Automatic updates pause while traffic is pinned. After fixing `main`, deploy the reviewed fix with an operator-controlled rollout, verify it, then restore routing to the latest healthy revision. Avoid switching back to the failed revision.
