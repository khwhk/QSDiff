#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash scripts/baseline.sh {APN|ASTGI|HyperIMTS|Hi_Patch|Warpformer} {HumanActivity|MIMIC_III|P12|USHCN} [main.py options]" >&2
    exit 2
fi

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
model="$1"
set_dataset_args "$2"
shift 2

batch_size=32
if [[ "$DATASET" == USHCN ]]; then batch_size=16; fi

case "$model" in
    APN)
        model_args=(--n_layers 2 --n_heads 8)
        case "$DATASET" in
            HumanActivity) model_args+=(--d_model 56 --n_patches_list 300 --tpatchgnn_te_dim 8 --learning_rate 0.01) ;;
            MIMIC_III) model_args+=(--d_model 16 --n_patches_list 50 --tpatchgnn_te_dim 16 --learning_rate 0.02) ;;
            P12) model_args+=(--d_model 24 --n_patches_list 20 --tpatchgnn_te_dim 8 --learning_rate 0.03 --dropout 0.1) ;;
            USHCN) model_args+=(--d_model 6 --n_patches_list 100 --tpatchgnn_te_dim 32 --learning_rate 0.01 --dropout 0.1) ;;
        esac
        ;;
    ASTGI)
        # Limit memory used by point-wise neighbor messages.
        model_args=(--d_model 32 --batch_size 2)
        ;;
    HyperIMTS)
        case "$DATASET" in
            HumanActivity) model_args=(--d_model 128 --n_layers 3 --n_heads 1) ;;
            MIMIC_III) model_args=(--d_model 256 --n_layers 2 --n_heads 4) ;;
            P12) model_args=(--d_model 256 --n_layers 1 --n_heads 8) ;;
            USHCN) model_args=(--d_model 256 --n_layers 1 --n_heads 1) ;;
        esac
        ;;
    Hi_Patch)
        model_args=(--collate_fn collate_fn_patch --n_layers 4)
        case "$DATASET" in
            HumanActivity) model_args+=(--d_model 128 --n_heads 1 --patch_len 500 --patch_stride 500) ;;
            MIMIC_III) model_args+=(--d_model 32 --n_heads 1 --patch_len 12 --patch_stride 12) ;;
            P12) model_args+=(--d_model 32 --n_heads 1 --patch_len 6 --patch_stride 6) ;;
            USHCN) model_args+=(--d_model 32 --n_heads 8 --patch_len 6 --patch_stride 6) ;;
        esac
        ;;
    Warpformer)
        model_args=(--d_model 64 --n_heads 1 --dropout 0.0)
        case "$DATASET" in
            HumanActivity) model_args+=(--n_layers 3) ;;
            MIMIC_III) model_args+=(--n_layers 4) ;;
            P12|USHCN) model_args+=(--n_layers 1) ;;
        esac
        ;;
    *)
        echo "Unknown baseline: $model" >&2
        exit 2
        ;;
esac

output="$(new_run "baseline/$model")"
run_command "$PYTHON_BIN" main.py --is_training 1 --model_name "$model" --model_id "$model" \
    --checkpoints "$output" "${DATASET_ARGS[@]}" --seed_base "$SEED_BASE" --itr "$ITR" \
    --train_epochs 300 --patience 10 --val_interval 1 --lr_scheduler DelayedStepDecayLR \
    --num_workers 10 --batch_size "$batch_size" --learning_rate 0.001 --dropout 0.05 --loss MSE \
    "${model_args[@]}" "$@"
