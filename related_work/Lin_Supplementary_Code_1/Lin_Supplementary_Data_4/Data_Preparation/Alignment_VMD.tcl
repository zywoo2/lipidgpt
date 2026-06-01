# source C:/Users/DELL/Desktop/Alignment.tcl

# Get the top molecule
set top [atomselect top all]   

# Molecule to be rotated
set molstr   {      resname str      } 

# Use the vector from hydrophobic to hydrophilic to align it parallel to the Z-axis
set qinshui {      name N39   }              
set shushui {     resname str   }   
# Align the molecule to a reference point after rotation
set cankao   {     name N39    } 
# Further rotate to align the vector yzcankao12 parallel to the YZ plane  
set yzcankao1  {     name C32     }   
set yzcankao2   {     name C34    }         


# Process each frame
for {set i 0} {$i < [molinfo top get numframes]} {incr i 1} {
      # Set the current frame
      molinfo top set frame $i  
      puts "$i"

       # Get the center
      set mol [atomselect top "    $molstr   " frame $i]
      set sel_qinshui [atomselect top "    $qinshui   " frame $i]
      set center1 [measure center $sel_qinshui]
      set sel_shushui [atomselect top "    $shushui   " frame $i]
      set center2 [measure center $sel_shushui]
     
      # Translation matrix to move to origin
      set sel_cankao [atomselect top "    $cankao   " frame $i]
      set c_cankao [lindex [$sel_cankao get {x y z}] 0]
      set tran [transoffset [vecinvert $c_cankao]]
      # Calculate vector
      set vectorZ [vecsub  $center2 $center1]
      # Get the matrix to align vectorZ to the z-axis
      set m2X [transvecinv $vectorZ]
      set mY [transaxis y 90] 
      # Align the Z-axis with the hydrophobic-to-hydrophilic center line
      $mol  move [transmult  $mY $m2X  $tran ]
      
      
      # Get the matrix to align vectorY to the y-axis
      set sel_cankao1 [atomselect top "    $yzcankao1   " frame $i]
      set sel_cankao2 [atomselect top "    $yzcankao2   " frame $i]
      set c_cankao1 [measure center $sel_cankao1]
      set c_cankao2 [measure center $sel_cankao2]
      set vectorY [vecsub  $c_cankao1 $c_cankao2]
      set vector_xy [list  [lindex $vectorY 0] [lindex $vectorY 1] 0]
      set m2X [transvecinv $vector_xy]
      set mZ [transaxis z 90] 
      
      set aligning [transoffset [list 30 30 30]]

      $mol  move [transmult $aligning  $mZ  $m2X ]
}

# source C:/Users/DELL/Desktop/Alignment.tcl
