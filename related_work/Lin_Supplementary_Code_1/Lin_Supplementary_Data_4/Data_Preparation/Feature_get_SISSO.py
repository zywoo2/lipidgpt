import numpy as np



def process_rows(data, up, dn, start, end, step):
    """Process rows of the data to find lengths within the given bounds."""
    lengths = []
    for row in range(start, end+1, step):
        #print (row)
        row_i = data[row - 1]  # Adjusting for zero-based index
        #print(row_i)
        indices = np.where((row_i >= up) & (row_i <= dn))[0]
        length=0.1
        if len(indices) > 0:
            length = indices[-1] + 1 - (indices[0] + 1)
        lengths.append(length)
    return lengths


def process_columns(data, up, dn, start, end, step):
    """Process columns of the data to find lengths within the given bounds."""
    lengths = []
    heads = []
    tails= []
    for col in range(start, end+1, step):
        col_i = data[:, col - 1]  # Adjusting for zero-based index
        indices = np.where((col_i >= up) & (col_i <= dn))[0]
        length=0.1
        tail=0
        head=0
        if len(indices) > 0:
            length =indices[-1] + 1 - (indices[0] + 1)
            head=indices[-1] +1
            tail=indices[0] +1
        lengths.append(length)
        heads.append(head)
        tails.append(tail)
    return lengths,heads,tails


def get_W(data, up, dn, colnum):
    """Process rows of the data to find lengths within the given bounds."""
    #print (colnum,up,dn)
    col_i = data[:, colnum - 1]  # Adjusting for zero-based index
    #print(col_i)
    indices = np.where((col_i >= up) & (col_i <= dn))[0]
    #print(indices)
    rownum = int((indices[-1] + indices[0])/2)
    
    row_i = data[rownum - 1]  # Adjusting for zero-based index
    indicesrow = np.where((row_i >= up) & (row_i <= dn))[0]
    Wide =indicesrow[-1] + 1 - (indicesrow[0] + 1)
    return Wide

start=30
end=70 
step=10 
ndata=122
up1=0.4
up2=0.1 
dn=10

head_tail1 = np.zeros((ndata, 4 * (end + step - start) // step))
outdata1 = np.zeros((ndata, 4 * (end + step - start) // step))
for i in range(1, ndata + 1):
    data_YZ = np.loadtxt(f'data/YZ/{i}.txt')
    row_lengths_YZ = process_rows(data_YZ, up1, dn, start, end, step)
    col_lengths_YZ,col_head_YZ,col_tail_YZ = process_columns(data_YZ, up1, dn, start, end, step)

    data_XZ = np.loadtxt(f'data/XZ/{i}.txt')
    row_lengths_XZ = process_rows(data_XZ, up1, dn, start, end, step)
    col_lengths_XZ,col_head_XZ,col_tail_XZ  = process_columns(data_XZ, up1, dn, start, end, step)

    outdata1[i - 1] = row_lengths_YZ + col_lengths_YZ + row_lengths_XZ + col_lengths_XZ
    head_tail1[i - 1] = col_head_YZ + col_tail_YZ + col_head_XZ + col_tail_XZ

head_tail2 = np.zeros((ndata, 4 * (end + step - start) // step))
outdata2 = np.zeros((ndata, 4 * (end + step - start) // step))
for i in range(1, ndata + 1):
    data_YZ = np.loadtxt(f'data/YZ/{i}.txt')
    row_lengths_YZ = process_rows(data_YZ, up2, dn, start, end, step)
    col_lengths_YZ,col_head_YZ,col_tail_YZ = process_columns(data_YZ, up2, dn, start, end, step)

    data_XZ = np.loadtxt(f'data/XZ/{i}.txt')
    row_lengths_XZ = process_rows(data_XZ, up2, dn, start, end, step)
    col_lengths_XZ,col_head_XZ,col_tail_XZ  = process_columns(data_XZ, up2, dn, start, end, step)

    outdata2[i - 1] = row_lengths_YZ + col_lengths_YZ + row_lengths_XZ + col_lengths_XZ
    head_tail2[i - 1] = col_head_YZ + col_tail_YZ + col_head_XZ + col_tail_XZ

Wide = np.zeros((ndata, 4))
row=50
for i in range(1, ndata + 1):
    data_YZ = np.loadtxt(f'data/YZ/{i}.txt')
    Wide[i-1,0]=get_W(data_YZ, up1, dn, row) 
    Wide[i-1,1]=get_W(data_YZ, up2, dn, row) 
    data_XZ = np.loadtxt(f'data/XZ/{i}.txt')
    Wide[i-1,2]=get_W(data_XZ, up1, dn, row) 
    Wide[i-1,3]=get_W(data_XZ, up2, dn, row) 
    print(i,Wide[i-1])

fetureout = np.zeros((ndata, 22))
#A
fetureout[:, 0] = (head_tail1[:, 2]  - head_tail1[:, 1])  /step   #Ay1
fetureout[:, 1] = (head_tail1[:, 2]  - head_tail1[:, 3])  /step   #Ay2
fetureout[:, 0], fetureout[:, 1] = np.where(fetureout[:, 0] < fetureout[:, 1], (fetureout[:, 1], fetureout[:, 0]), (fetureout[:, 0], fetureout[:, 1]))
fetureout[:, 2] = (head_tail2[:, 2]  - head_tail2[:, 1])  /step   #Ayi1
fetureout[:, 3] = (head_tail2[:, 2]  - head_tail2[:, 3])  /step   #Ayi2
fetureout[:, 2], fetureout[:, 3] = np.where(fetureout[:, 2] < fetureout[:, 3], (fetureout[:, 3], fetureout[:, 2]), (fetureout[:, 2], fetureout[:, 3]))
fetureout[:, 4] = (head_tail1[:, 12] - head_tail1[:, 11]) /step   #Ax1
fetureout[:, 5] = (head_tail1[:, 12] - head_tail1[:, 13]) /step   #Ax2
fetureout[:, 4], fetureout[:, 5] = np.where(fetureout[:, 4] < fetureout[:, 5], (fetureout[:, 5], fetureout[:, 4]), (fetureout[:, 4], fetureout[:, 5]))
fetureout[:, 6] = (head_tail2[:, 12] - head_tail2[:, 11]) /step   #Axi1
fetureout[:, 7] = (head_tail2[:, 12] - head_tail2[:, 13]) /step   #Axi2
fetureout[:, 6], fetureout[:, 7] = np.where(fetureout[:, 6] < fetureout[:, 7], (fetureout[:, 7], fetureout[:, 6]), (fetureout[:, 6], fetureout[:, 7]))
#dA
fetureout[:, 8] = np.abs(fetureout[:, 0]  - fetureout[:, 1])     #|Ay1-Ay2|
fetureout[:, 9] = np.abs(fetureout[:, 2]  - fetureout[:, 3])     #|Ax1-Ax2|
fetureout[:, 10] = np.abs(fetureout[:, 4]  - fetureout[:, 5])    #|Ayi1-Ayi2|
fetureout[:, 11] = np.abs(fetureout[:, 6]  - fetureout[:, 7])    #|Axi1-Axi2|
#W L 

fetureout[:, 12] = Wide[:, 0]   #Wy
fetureout[:, 13] = outdata1[:, 7]   #L
fetureout[:, 14] = Wide[:, 2]   #Wx  
fetureout[:, 15] = Wide[:, 1]   #Wyi 
fetureout[:, 16] = outdata2[:, 7]   #Li
fetureout[:, 17] = Wide[:, 3]   #Wxi 
#R
fetureout[:, 18] = fetureout[:, 13] / fetureout[:, 12] #Ry
fetureout[:, 19] = fetureout[:, 13] / fetureout[:, 14] #Rx
fetureout[:, 20] = fetureout[:, 16] / fetureout[:, 15] #Ryi
fetureout[:, 21] = fetureout[:, 16] / fetureout[:, 17] #Rxi

np.savetxt('rowcolout1.data', outdata1, delimiter=' ', fmt='%d')
np.savetxt('rowcolout2.data', outdata2, delimiter=' ', fmt='%d')
np.savetxt('head-tail1.data', head_tail1, delimiter=' ', fmt='%d')
np.savetxt('head-tail2.data', head_tail2, delimiter=' ', fmt='%d')
np.savetxt('fetureout.data', fetureout, delimiter=' ', )