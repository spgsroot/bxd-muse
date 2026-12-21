#!/usr/bin/env bash
# Installs a versioned, loopback-only service. Never downloads weights or overwrites the local config.
set -euo pipefail
cd "$(dirname "$0")"
root=${DESTDIR:-}
if [[ -n "$root" && ( "$root" != /* || "$root" == / ) ]];then echo 'Use an absolute staging path' >&2;exit 1;fi
if [[ -z "$root" && $EUID -ne 0 ]];then echo 'Run with sudo or stage using DESTDIR.' >&2;exit 1;fi
if [[ ${1:-} == --deps ]]; then
  [[ -z "$root" ]] || exit 1
  apt-get update
  apt-get install -y --no-install-recommends build-essential cmake ninja-build python3 ca-certificates
  echo 'Use an installed NVIDIA driver and CUDA toolkit 12.8+ to rebuild. No driver has been changed.'
  exit 0
fi
[[ $# == 0 ]] || { echo 'Usage: install.sh [--deps]'; exit 2; }
if [[ ! -x build/bxd ]];then echo 'Missing build/bxd. Run ./build-linux.sh as an ordinary user first.' >&2;exit 1;fi
if [[ -z "$root" ]];then
  command -v nvidia-smi >/dev/null && nvidia-smi -L || { echo 'NVIDIA driver not ready' >&2;exit 1; }
  if ! id -u bxd-muse >/dev/null 2>&1;then useradd --system --user-group --home-dir /var/lib/bxd-muse --shell /usr/sbin/nologin bxd-muse;fi
  for group in video render;do if getent group "$group" >/dev/null;then usermod -a -G "$group" bxd-muse;fi;done
  if [[ ! -d /srv/bxd/models ]];then install -d -o root -g bxd-muse -m 0750 /srv/bxd/models;fi
fi
base="$root/opt/bxd-muse"
version=$(sha256sum build/bxd deploy/{muse,bench}.py | sha256sum | cut -c1-16)
release="$base/releases/$version"
install -d "$release" "$root/etc/systemd/system" "$root/etc"
install -m 0755 build/bxd "$release/bxd"
install -m 0644 deploy/{bench,muse}.py "$release/"
if [[ ! -e "$root/etc/bxd-muse.conf" ]];then install -m 0644 deploy/bxd-muse.conf "$root/etc/";fi
install -m 0644 deploy/bxd-muse.service "$root/etc/systemd/system/"
if [[ -L "$base/current" && $(readlink "$base/current") != "releases/$version" ]];then ln -sfn "$(readlink "$base/current")" "$base/previous";fi
ln -sfn "releases/$version" "$base/current.new"
mv -Tf "$base/current.new" "$base/current"
if [[ -z "$root" ]];then
  systemctl daemon-reload
  systemd-analyze verify /etc/systemd/system/bxd-muse.service
  echo 'Installed, not started. Verify model paths and service permissions, then: sudo systemctl enable --now bxd-muse'
else echo "Staged $version in $base";fi
