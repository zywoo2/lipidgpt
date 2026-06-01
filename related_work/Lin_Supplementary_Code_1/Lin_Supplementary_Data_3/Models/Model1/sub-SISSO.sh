#!/bin/bash

#SBATCH -N1 
#SBATCH -n56 
#SBATCH -pcp6 
#SBATCH -J LR-SISSO

source /fs2/home/gaoyr/luor/SISSO/SISSO-master/env-set 
ulimit -s unlimited
rm -r SISSO.out*
cp in.sisso SISSO.in
yhrun SISSO
cp SISSO.out out.sisso
