#!/usr/bin/env bash
# Render HF Jobs specs by default. --submit is for a separately approved run.
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 2; }
hf_jobs() {
    if [[ $1 == --dry-run ]]; then
        (
            # hf can resolve or refresh credentials even before its dry-run branch.
            home=$(mktemp -d)
            trap 'rm -rf -- "$home"' EXIT
            env -i "PATH=$PATH" "HOME=$home" "HF_HOME=$home" HF_HUB_OFFLINE=1 \
                HF_HUB_DISABLE_UPDATE_CHECK=1 NO_COLOR=1 hf jobs run "$@"
        )
    else
        exec hf jobs run "$@"
    fi
}
configs="$(cd "$(dirname "${BASH_SOURCE[0]}")/../configs" && pwd)"
role="${1:-}"
case "$role" in
    gemma-sft|gemma-server|gemma-trainer|qwen-server|qwen-trainer) ;;
    *) fail "Usage: $0 {gemma-sft|gemma-server|gemma-trainer|qwen-server|qwen-trainer} [--submit]" ;;
esac

mode=(--dry-run --format human)
if (( $# != 1 )); then
    [[ $# == 2 && $2 == --submit ]] || fail 'Only --submit may follow the role.'
    [[ ${HALO_CREDITS_CONFIRMED:-} == 1 ]] || fail 'Confirm approval and credit-only billing before submitting.'
    mode=(--detach)
fi

timeout=30m
[[ $role != *-server ]] || timeout=45m # The server starts before the trainer.
options=(--name "a774-$role" --timeout "$timeout")
if [[ $role != gemma-sft ]]; then
    group="${HALO_HF_GROUP:-a774-${role%%-*}-preview}"
    if [[ ${mode[0]} == --detach ]]; then
        : "${HALO_HF_GROUP:?Set a fresh network group; use it for both jobs}"
    fi
    options+=(--network-group "$group" --env NCCL_IB_DISABLE=1 --env NCCL_NET=Socket)
fi
if [[ -n ${HF_NAMESPACE:-} ]]; then
    options+=(--namespace "$HF_NAMESPACE")
fi

model=Qwen/Qwen3-4B-Instruct-2507
flavor=h200
ranks=1
if [[ $role == gemma-* ]]; then
    model=google/gemma-4-26B-A4B-it
    if [[ $role != gemma-sft ]]; then
        model="${GEMMA_MODEL:-$model}"
        hub_name='[a-zA-Z0-9_]([a-zA-Z0-9_.-]{0,94}[a-zA-Z0-9_])?'
        [[ $model =~ ^$hub_name/$hub_name$ && $model != *..* && $model != *--* && $model != *.git ]] || \
            fail 'GEMMA_MODEL must be a Hub model ID (owner/repository).'
    fi
    if [[ ${mode[0]} == --detach ]]; then
        : "${HF_TOKEN:?Export an authorized HF token outside this script}"
        options+=(--secrets HF_TOKEN)
    fi
fi

if [[ $role == *-server ]]; then
    flags=()
    max_len=4096
    if [[ $role == gemma-server ]]; then
        flags+=(--moe-backend triton)
        max_len=8192
    fi
    # Bash 3.2 with nounset reports empty arrays as unbound.
    hf_jobs ${mode[@]+"${mode[@]}"} ${options[@]+"${options[@]}"} --flavor "$flavor" \
        --network-alias vllm --env VLLM_SERVER_DEV_MODE=1 \
        public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
        vllm serve "$model" --port 8000 --dtype auto --tensor-parallel-size 1 \
        --max-model-len "$max_len" --gpu-memory-utilization 0.85 \
        --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids \
        --logprobs-mode processed_logprobs --enable-prefix-caching ${flags[@]+"${flags[@]}"}
    exit
fi

method=grpo/online
if [[ $role == gemma-* ]]; then
    ranks=2
    flavor=h200x2
    if [[ ${mode[0]} == --detach ]]; then
        : "${GEMMA_RUN_BUCKET:?Set the existing owner/bucket with staged inputs}"
    fi
    options+=(--volume "hf://buckets/${GEMMA_RUN_BUCKET:-your-owner/halo-runs}:/run-data:rw")
fi

run_args=()
case "$role" in
    gemma-sft)
        method=sft
        config=sft-gemma4-operator.yaml
        run_args+=(--max_steps=10 --save_strategy=no --eval_strategy=no)
        ;;
    gemma-trainer)
        config=grpo-gemma4-operator-wc.yaml
        run_args+=(--max_steps=3 --save_strategy=no)
        ;;
    qwen-trainer) config=grpo-qwen3-4b-wc-smoke.yaml ;;
esac

config_yaml=$(<"$configs/$config")
if [[ $method == grpo/online && ${mode[0]} == --detach ]]; then
    : "${WHITECIRCLE_API_KEY:?Export the approved scoring key outside this script}"
    wc_env="${WHITECIRCLE_ENVIRONMENT_ID:-}"
    wc_policy="${WHITECIRCLE_POLICY_ID:-}"
    [[ $wc_env =~ ^[A-Za-z0-9_-]+$ && $wc_policy =~ ^[A-Za-z0-9_-]+$ ]] || \
        fail 'Set the White Circle environment and one existing policy ID.'
    config_yaml=${config_yaml//__WC_ENVIRONMENT_ID__/$wc_env}
    config_yaml=${config_yaml//__WC_POLICY_ID__/$wc_policy}
    options+=(--secrets WHITECIRCLE_API_KEY)
fi

# Pass the YAML as one command argument; hf parses --env values as line-based dotenv.
hf_jobs ${mode[@]+"${mode[@]}"} ${options[@]+"${options[@]}"} --flavor "$flavor" \
    public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash -c '
        set -euo pipefail
        config="$(mktemp -d)/job.yaml"
        method=$1 ranks=$2 model=$3
        printf "%s\n" "$4" > "$config"
        shift 4
        if [[ $method == grpo/online ]]; then
            set -- "$@" "--vllm_server_host=${HF_NETWORK_GROUP_PREFIX:?}vllm" --vllm_server_port=8000
        fi
        exec halo launch "$method" "$config" -n "$ranks" -- "--model_name_or_path=$model" "$@"
    ' halo-job "$method" "$ranks" "$model" "$config_yaml" ${run_args[@]+"${run_args[@]}"}
