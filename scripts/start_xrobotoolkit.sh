#!/usr/bin/env bash
# Start the installed XRoboToolkit PC Service, or report an existing listener.
set -euo pipefail

service_script="${XROBO_TOOLKIT_SERVICE_SCRIPT:-/opt/apps/roboticsservice/runService.sh}"
service_port="${XROBO_TOOLKIT_PORT:-60061}"

if [[ ! "$service_port" =~ ^[0-9]{1,5}$ ]] || (( 10#$service_port < 1 || 10#$service_port > 65535 )); then
    printf 'Invalid XRoboToolkit port: %s\n' "$service_port" >&2
    exit 2
fi

if command -v ss >/dev/null; then
    if listeners=$(ss -H -ltn "sport = :$service_port") && [[ -n "$listeners" ]]; then
        printf 'XRoboToolkit SDK port %s is already listening.\n' "$service_port"
        exit 0
    fi
fi

if [[ ! -r "$service_script" ]]; then
    printf 'XRoboToolkit launcher not found: %s\n' "$service_script" >&2
    printf 'Install PC Service or set XROBO_TOOLKIT_SERVICE_SCRIPT.\n' >&2
    exit 1
fi

cd -- "$(dirname -- "$service_script")"
exec bash "./$(basename -- "$service_script")"
