import math
import os
import sys

idx = float(sys.argv[1])

r = round(1-idx/20,2)
sigmaA = 40
sigmaB = 40*r
delta_A = 80
delta_B = 1.572*math.exp(3.93*r)
delta_C = 14.42*math.exp(1.713*r)
     
gap = int(sigmaB+delta_B)
gapz = int((sigmaA+sigmaB)/2+delta_C)

if idx == 0:
	numx = 1
	numy = 1
elif idx % 2 == 0:
	numx = idx//2
	numy = numx + 1
else:
	numx = (idx+1)//2
	numy = numx
numz = 1

def space(num):
	return int((num + 1)*gap/2)

R = ((-540/120*numx*gap+space(-numx))**2+(-540/120*numy*gap+space(-numy))**2+(gapz*8+gap*(numz-1)+sigmaB)**2)**(1/2)+400

os.makedirs('inits', exist_ok=True)
file_name = f'init_{str(int(r*100))}.txt'
with open(os.path.join('inits',file_name),'w') as file:
	for i in range(-540,660,120):
		for j in range(-540,660,120):
			for k in range(-gapz*4,gapz*6,gapz*2):
				file.write(f"0 {i} {j} {k} {sigmaA} {sigmaB} {delta_A} {delta_B} {delta_C} {R}\n")
				for l in range(space(-numx),space(numx),gap):
					for m in range(space(-numy),space(numy),gap):
						for n in range(space(-numz),space(numz),gap):
							file.write(f"1 {i/120*numx*gap+l} {j/120*numy*gap+m} {k-gapz+n} {sigmaA} {sigmaB} {delta_A} {delta_B} {delta_C} {R}\n")

file.close()
## [1 2 5 10 20 30 44 60 78 100]
## [1 3 8 15 24 35 48 63 80]
## [1x1 1x1 2x1 2x2 3x2 3x3 4x3 4x4 5x4 5x5 6x5 6x6 7x6 7x7 8x7 8x8 9x8 9x9 10x9]
## [1 1 2 4 6 9 12 16 20 25 30 36 42 49 56 64 72 81 90]
## [0 1 2 3 4 5 6  7  8  9  10 11 12 13 14 15 16 17 18]