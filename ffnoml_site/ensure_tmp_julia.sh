#!/bin/bash
# Make sure the regression's Julia, /tmp/julia-VERSION, is complete on every host given, and install it there if not.
# Why /tmp: the julia module lives on StorNext, and when several processes start at once (every MPI test) the mmap of
# its libraries' code is interrupted inside the StorNext client (ERESTARTSYS) and the start fails with "failed to map
# segment from shared object"; a local copy does not. /tmp is the only local disk with room, and its cleaner deletes
# files nobody has read for a while (the stdlib sources first: "Package Random not found"). So every file of the
# release, listed at install time, is checked, and a missing one reinstalls the official tarball (SHA-256 checked).
# usage: ensure_tmp_julia.sh VERSION HOST...          e.g. ensure_tmp_julia.sh 1.12.6 hyades14 eagle7
set -o errexit -o nounset -o pipefail

version=${1:?usage: ensure_tmp_julia.sh VERSION HOST...}; shift
for host in "$@"; do
    ssh -o BatchMode=yes "${host}" bash -s -- "${version}" <<'EOF'
set -o errexit -o nounset -o pipefail
version=$1; prefix=/tmp/julia-${version}; list=${prefix}/.release-files; host=$(hostname -s)
tarball=julia-${version}-linux-x86_64.tar.gz; site=https://julialang-s3.julialang.org/bin
complete() {
    [[ -x ${prefix}/bin/julia && -s ${list} ]] || return 1
    while IFS= read -r file; do [[ -e ${prefix}/${file} ]] || return 1; done < "${list}"
}
exec 9> "/tmp/julia-${version}.lock"; flock 9      # one install at a time per host
if complete; then echo "${host}: ${prefix} complete"; exit 0; fi
echo "${host}: ${prefix} missing or incomplete, installing the official ${tarball}"
work=$(mktemp -d "/tmp/julia-${version}.XXXXXX"); trap 'rm -rf "${work}"' EXIT; cd "${work}"
curl -sSfLO "${site}/linux/x64/${version%.*}/${tarball}"
curl -sSfL "${site}/checksums/julia-${version}.sha256" | grep " ${tarball}\$" > checksum
[[ -s checksum ]] && sha256sum --quiet -c checksum
tar -xzf "${tarball}"
tar -tzf "${tarball}" | sed "s|^julia-${version}/||" | grep -v '/$' | grep . > "julia-${version}/.release-files"
rm -rf "${prefix}"; mv "julia-${version}" "${prefix}"
complete
echo "${host}: ${prefix} installed"
EOF
done
