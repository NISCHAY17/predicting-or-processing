param(
    [Parameter(Mandatory=$true)][string]$Bucket,
    [Parameter(Mandatory=$true)][string]$Project,
    [string]$Location = "us-central1",
    [switch]$RemoveLocalAfterVerify
)

$ErrorActionPreference = "Stop"

Write-Host "Ensuring GCS bucket gs://$Bucket exists in $Project ($Location)..."
gcloud storage buckets create "gs://$Bucket" `
    --project="$Project" `
    --location="$Location" `
    --uniform-bucket-level-access `
    --public-access-prevention `
    --quiet

Write-Host "Uploading cached Databento GC datasets and manifest..."
gcloud storage cp data/raw/* "gs://$Bucket/datasets/raw/" --project="$Project" --quiet
gcloud storage cp data/processed/* "gs://$Bucket/datasets/processed/" --project="$Project" --quiet
gcloud storage cp datasets/manifests/gc_20261113_20261228_manifest.json "gs://$Bucket/datasets/manifests/" --project="$Project" --quiet

Write-Host "Verifying uploaded objects:"
gcloud storage ls -r "gs://$Bucket/datasets/" --project="$Project" --quiet

if ($RemoveLocalAfterVerify) {
    Write-Host "Removing local cached data/ files per cloud-only directive..."
    Remove-Item -Path "data/raw/*" -Force
    Remove-Item -Path "data/processed/*" -Force
    Write-Host "Local cached datasets removed."
} else {
    Write-Host "Re-run with -RemoveLocalAfterVerify once checksums are confirmed in GCS."
}
