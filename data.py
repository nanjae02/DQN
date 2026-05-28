import numpy as np

file_name = "강화학습/ft10.txt"
with open(file_name,'r') as file:
    
    matrix = []
    for line in file:
        row = line.split()
        for i in range(len(row)):
            row[i] = int(row[i])
        matrix.append(row)

job_size = len(matrix)

machine = []
time = []

for i in range(len(matrix)):
    mrow = []
    trow = []
    mrow.clear()
    trow.clear()
    for j in range(len(matrix[0])):
        if j %2 == 0:
            m_num = matrix[i][j]
            mrow.append(m_num)
        else:
            t_num = matrix[i][j]
            trow.append(t_num)
    machine.append(mrow)
    time.append(trow)
    
machine = np.array(machine) # 기계 번호 행렬
time = np.array(time) # processing time 행렬
