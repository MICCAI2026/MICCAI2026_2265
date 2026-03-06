#!/usr/bin/env bash

# an example to do pre-training
# > cd /path/to/MDM
# > bash scripts/pretrain.sh experiment_name

####### template begins #######
SCRIPTS_DIR='Path of Script'
cd "${SCRIPTS_DIR}"
MULCONSIST_DIR='Path of Experimrnts'
echo "MDM_DIR=${MULCONSIST_DIR}"

shopt -s expand_aliases
alias python=python3
alias to_scripts_dir='cd "${SCRIPTS_DIR}"'
alias to_MULCONSIST_DIR='cd "${MULCONSIST_DIR}"'
alias print='echo "$(date +"[%m-%d %H:%M:%S]") (exp.sh)=>"'
function mkd() {
  mkdir -p "$1" >/dev/null 2>&1
}


EXP_NAME="Name of Experiment"

EXP_DIR="${MULCONSIST_DIR}/output_${EXP_NAME}"


print "===================== Args ====================="
print "EXP_NAME: ${EXP_NAME}"
print "[other_args sent to launch.py]: ${*:2}"
print "================================================"
print ""


print "============== Pretraining starts =============="
to_scripts_dir
touch ~/wait1
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python launch.py \
--main_py_relpath main.py \
--exp_name "${EXP_NAME}" \
--exp_dir "${EXP_DIR}" \
--num_nodes=1 \
--ngpu_per_node=8 \
--node_rank=0 \
--master_address=128.0.1.4 \
--master_port=1019 \
--data_path=data_path \
--model=unet \
--opt=adamw \
--bs=12 \
--ep=100 \
--wp_ep=10 \
--base_lr=1e-4 \
--dataloader_workers=8 \
--input_size=96 \
--mask=0.75
print "============== Pretraining ends =============="
rm ~/wait1