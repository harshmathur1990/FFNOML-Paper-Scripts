# run on hyades1 (Olivia ssh master): the continuation configs with the target offset 1e-30, checked, and the two jobs
set -e
O="-o BatchMode=yes -o ControlPath=$HOME/.ssh/olivia"
scp $O /mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_20261216/conf_cont_H.dat /mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_20261216/conf_cont_CA.dat harshm@olivia.sigma2.no:/cluster/work/projects/nn2834k/harshm/outputs/gnn_ffnoml_6x6/ < /dev/null
ssh -n $O harshm@olivia.sigma2.no "cd /cluster/work/projects/nn2834k/harshm/outputs/gnn_ffnoml_6x6 && md5sum conf_cont_H.dat conf_cont_CA.dat code/gnn_train.py && grep -h 'offset =' conf_cont_H.dat conf_cont_CA.dat && cd /cluster/work/projects/nn2834k/harshm/outputs/gnn_ffnoml_6x6/H && sbatch --job-name=gnn6x6c_H ../train_olivia.sbatch H 777 conf_cont && cd /cluster/work/projects/nn2834k/harshm/outputs/gnn_ffnoml_6x6/CA && sbatch --job-name=gnn6x6c_CA ../train_olivia.sbatch CA 777 conf_cont"
