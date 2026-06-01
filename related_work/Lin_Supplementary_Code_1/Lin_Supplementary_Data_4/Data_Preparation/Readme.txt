The Alignment_VMD.tcl script is a VMD script designed for aligning molecules after VMD reads molecular dynamics trajectories. Once aligned, the script can output atomic coordinate files from the aligned trajectories. Using these atomic coordinates, software such as Origin, Excel, or MATLAB can be utilized to plot and normalize projection matrices on the XZ and YZ planes.

The data folder contains the spatial conformation density maps (projection density matrices (100×100)) of the XZ and YZ planes for all training and testing molecules referenced in this study.

The Feature_get_SISSO.py Python script reads the density matrices from the data folder to extract structural descriptors. The extracted features are saved in the featureout.data file.

The model folder includes six models, with the main subfolder containing the model reported in the main text. Each model folder contains SISSO input settings, input data, and model output files.

For installation and execution of SISSO, please refer to the open-source code on GitHub:
https://github.com/rouyang2017/SISSO
Reference:
R. Ouyang, S. Curtarolo, E. Ahmetcik, M. Scheffler, and L. M. Ghiringhelli, Phys. Rev. Mater. 2, 083802 (2018).