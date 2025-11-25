###############
### Modules ###
###############

from hoomd import *
from hoomd import md
from hoomd import deprecated
import os
import numpy as np
import random
import sys

###############
###############

#####################################
### Read in initial configuration ###
#####################################

seed = sys.argv[2]
idx = float(sys.argv[1])
r = round(1-idx/20,2)
ratio = str(int(r*100))

# Read in file
file_name = f'init_{ratio}.txt'
f = open(os.path.join('inits',file_name),'r')
message = f.readlines()
pts_config = []
type_config = []
diameter_config = []
num_large = 0
num_small = 0
for line in message:

  # Read file
  tmp_line = line
  type_tmp,x_tmp,y_tmp,z_tmp,sigma_large,sigma_small,delta_A,delta_B,delta_C,R_wall = tmp_line.split()
  pts_tmp = [float(x_tmp),float(y_tmp),float(z_tmp)]  

  # Add
  pts_config.append(pts_tmp)
  type_config.append(int(type_tmp))
  if int(type_tmp) == 0:
    diameter_config.append(float(sigma_large))
    num_large += 1
  elif int(type_tmp) == 1:
    diameter_config.append(float(sigma_small))
    num_small += 1

# Close file
f.close()

# Particle diameter
sigma_large = float(sigma_large)
sigma_small = float(sigma_small)
sigmas = [sigma_large,sigma_small]

delta_A = float(delta_A)
delta_B = float(delta_B)
delta_C = float(delta_C)
deltas = [delta_A,delta_C,delta_B]

# Wall radius
R_wall = float(R_wall)

# Final wall radius
phi = 0.56
R_final = ((2.0/phi)*(num_large*((delta_A+sigma_large)/2)**3+num_small*((delta_B+sigma_small)/2)**3))**(1.0/3.0)

# Box size
Lx = R_wall*2
Lz = R_wall
plane_z = -Lz/2

## get plane z
pts_config = np.array(pts_config)
pts_config = pts_config + [0,0,plane_z-np.min(pts_config[:,2]) + sigma_small]

#####################################
#####################################

###################
### Set up sims ###
###################

# Looad HOOMD
context.initialize("--mode=cpu")

# Make snapshot
particle_types=['D','E']
snapshot = data.make_snapshot(N=len(type_config),
                box=data.boxdim(Lx=Lx, Ly=Lx, Lz=Lz),
                particle_types=particle_types)

# Define particle positions
snapshot.particles.resize(len(pts_config))
snapshot.particles.position[:] = pts_config
snapshot.particles.typeid[:] = type_config
snapshot.particles.diameter[:] = diameter_config

# Read in
system = init.read_snapshot(snapshot)

###################
###################

###############################
### Define potential params ###
###############################

# Neighbor list
nl = md.nlist.cell()

# LJ parameters
kbt = 0.8
eps_rep = 1.0
rcut = 2**(1/6)

def lj(r, rmin, rmax, epsilon, sigma, delta):
    V = 4 * epsilon * ( (sigma/(r-delta))**12 - (sigma/(r-delta))**6) + epsilon
    F = -24 * epsilon * (r**6-6*delta*r**5+15*delta**2*r**4-20*delta**3*r**3+15*delta**4*r**2-6*delta**5*r-2*sigma**6+delta**6)*sigma**6/(r-delta)**13
    return (V, F)

# LJ Shape Potential
table = md.pair.table(width=10000, nlist=nl)

# Set repulsive interactions
for i in range(2):
  for j in range(2):
    size = (sigmas[i]+sigmas[j])/2
    delta = deltas[i+j]
    table.pair_coeff.set(particle_types[i],particle_types[j],func=lj,rmin=0.8*size+delta,rmax=rcut*size+delta,coeff=dict(epsilon=eps_rep,sigma=size,delta=delta))

wallstructure = md.wall.group()
wallstructure.add_sphere(origin=(0, 0, plane_z), r = R_wall, inside=True)
wallstructure.add_plane(normal=(0.0,0.0,1.0),origin=(0.0,0.0,plane_z))

wall_force_slj = md.wall.force_shifted_lj(wallstructure, r_cut=2**(1/6))
for i in range(2):
  wall_force_slj.force_coeff.set(particle_types[i], epsilon=kbt, sigma = sigmas[i]/2, r_cut=(sigmas[i]/2)*rcut)
###############################
###############################

####################################
### Set up integration and dumps ###
####################################

# Group
full = group.all()

## Set up the system
md.integrate.mode_standard(dt=0.001)
integrator = md.integrate.nvt(group=full, kT=kbt, tau=1.0)
integrator.randomize_velocities(seed=int(seed))

# Dumps
directory = os.path.join(f'seed_{seed}','compression_runs')
os.makedirs(directory, exist_ok=True)
gsd_name = f'compression_{ratio}.gsd'
gsd_dump = dump.gsd(
    filename=os.path.join(directory,gsd_name),
    period=5E4,
    phase=0,
    group=full,
    overwrite=True)

# Run
run(5E5)

### Compress spherical confinement ###
LvariantX = variant.linear_interp(points = [
    (0, Lx),
    (5E6, R_final*2)], zero='now')
LvariantZ = variant.linear_interp(points = [
    (0, Lz),
    (5E6, R_final)], zero='now')
box_resize = update.box_resize(Lx = LvariantX, Ly = LvariantX, Lz = LvariantZ, phase=-1, scale_particles=True, period=10000)

util.quiet_status()
R_array = np.linspace(R_wall,R_final,500)
for i in range(0,len(R_array)):
  print(i,R_array[i])

  plane_z = system.box.Lz*-1/2
  wallstructure.del_sphere(0)                
  wallstructure.add_sphere(origin=(0, 0, plane_z), r = R_array[i])
  wallstructure.del_plane(0)                
  wallstructure.add_plane(normal=(0.0,0.0,1.0),origin=(0.0,0.0,plane_z))

  # Run
  run(1E4,quiet=True)
util.unquiet_status()
######################################
plane_z = system.box.Lz*-1/2
wallstructure.del_sphere(0)                
wallstructure.add_sphere(origin=(0, 0, plane_z), r = R_array[i])
wallstructure.del_plane(0)                
wallstructure.add_plane(normal=(0.0,0.0,1.0),origin=(0.0,0.0,plane_z))
# Final run
run(5E6)

##########################
##########################
# sigma b = 0.6*sigma A
# 3 * num b
#r ratio 1:50
#stoich 1:20
