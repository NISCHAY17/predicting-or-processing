param(
    [Parameter(Mandatory=$true)][string]$Bucket,
    [Parameter(Mandatory=$true)][string]$Project,
    [Parameter(Mandatory=$true)][string]$ImageUri,
    [string]$Region = "us-central1",
    [string]$MachineType = "n1-standard-4",
    [string]$AcceleratorType = "",
    [int]$AcceleratorCount = 0
)

$ErrorActionPreference = "Stop"
$RunId = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$DisplayName = "pop-adaptive-gc-$RunId"

$WorkerSpec = "replica-count=1,machine-type=$MachineType,container-image-uri=$ImageUri"
if ($AcceleratorType -and $AcceleratorCount -gt 0) {
    $WorkerSpec = "$WorkerSpec,accelerator-type=$AcceleratorType,accelerator-count=$AcceleratorCount"
}

Write-Host "Submitting Vertex AI Custom Job $DisplayName on $Project ($Region)..."
gcloud ai custom-jobs create `
    --project="$Project" `
    --region="$Region" `
    --display-name="$DisplayName" `
    --worker-pool-spec="$WorkerSpec" `
    --args="--bucket=$Bucket,--dataset-file=gc_1m_features.parquet" `
    --quiet
