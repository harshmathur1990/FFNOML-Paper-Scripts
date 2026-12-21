#!/bin/bash
# Phase 7 step 2: the Hα syntheses of the intermediate atoms s1-s6 and of the tiago2 fine-structure atom (fs), in turn.
cd "$(dirname "${BASH_SOURCE[0]}")"
for name in s1 s2 s3 s4 s5 s6 fs; do
    atom=atom.h10_step2_${name}.yaml; [[ ${name} == fs ]] && atom=atom.h_fs_tiago2.yaml
    FFNO_H_ATOM=${atom} bash run.sh forward_step2_${name}.toml > outputs/step2/run_${name}.log 2>&1
    echo "${name} exit $?"
done
