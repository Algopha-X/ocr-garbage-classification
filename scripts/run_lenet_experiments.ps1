$ErrorActionPreference = "Stop"

Set-Location (Resolve-Path "$PSScriptRoot\..")

function Run-Step {
  param(
    [string]$Name,
    [scriptblock]$Command
  )
  Write-Host "== $Name =="
  & $Command
  if ($LASTEXITCODE -ne 0) {
    throw "Step failed: $Name (exit code $LASTEXITCODE)"
  }
}

Run-Step "LeNet5 on MNIST" {
  docker compose run --rm mindspore-gpu python src/train_mnist_lenet.py `
    --epochs 5 `
    --batch_size 64 `
    --lr 1e-3
}

Run-Step "LeNet5 garbage fine-tune: freeze" {
  docker compose run --rm mindspore-gpu python src/train_lenet_garbage.py `
    --data_dir data/garbage_official `
    --pretrained checkpoints/lenet_mnist.ckpt `
    --mode freeze `
    --run_name lenet_garbage_freeze `
    --epochs 24 `
    --batch_size 32 `
    --lr 1e-3
}

Run-Step "LeNet5 garbage fine-tune: full" {
  docker compose run --rm mindspore-gpu python src/train_lenet_garbage.py `
    --data_dir data/garbage_official `
    --pretrained checkpoints/lenet_mnist.ckpt `
    --mode full `
    --run_name lenet_garbage_full `
    --epochs 24 `
    --batch_size 32 `
    --lr 1e-3
}

Run-Step "Plot LeNet5 freeze curve" {
  docker compose run --rm mindspore-gpu python src/plot_curves.py `
    --log logs/train_lenet_garbage_freeze.csv `
    --out results/curve_lenet_garbage_freeze.png
}

Run-Step "Plot LeNet5 full curve" {
  docker compose run --rm mindspore-gpu python src/plot_curves.py `
    --log logs/train_lenet_garbage_full.csv `
    --out results/curve_lenet_garbage_full.png
}

Write-Host "== Summaries =="
Get-Content results\summary_lenet_mnist.json -ErrorAction Stop
Get-Content results\summary_lenet_garbage_freeze.json -ErrorAction Stop
Get-Content results\summary_lenet_garbage_full.json -ErrorAction Stop
