#!/usr/bin/env bash
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run_point_forecast.sh" Exchange iTransformer "$@"
