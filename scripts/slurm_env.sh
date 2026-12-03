#!/usr/bin/env bash

CONFIG="${CONFIG:-configs/collect.yaml}"
# Conda compiler hooks can read unset variables during environment switches.
activate_env() {
  set +u
  source "$HOME/miniconda3/bin/activate" "$1"
  set -u
}

