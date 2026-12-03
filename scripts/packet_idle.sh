# Preflight only: never start a model until the exact requested board is idle.
wait_packet_idle() {
    local gpu="$1" tries="$2" delay="$3" probe="$4" line n
    for ((n=0;n<tries;n++)); do
        line=$("$probe") || return 1
        printf '%s\n' "$line" >> idle-attempts.txt
        [[ "$line" == "$gpu, "* ]] || return 1
        if [[ "$line" == "$gpu, 0, 0" ]]; then
            printf '%s\n' "$line" > idle.txt
            return 0
        fi
        sleep "$delay"
    done
    return 1
}
