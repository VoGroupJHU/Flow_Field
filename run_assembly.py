###############
### Modules ###
###############
import datetime
from hoomd import *
from hoomd import md
import os
import numpy as np
import random
import math
import sys

###############
###############

#####################################
### Read in initial configuration ###
#####################################

seed = sys.argv[2]
idx = float(sys.argv[1])
ratio = round(1-idx/20,2)
ratio_str = str(int(ratio*100))

# Read in file
file_name = f'init_{ratio_str}.txt'
f = open(os.path.join('inits',file_name),'r')
message = f.readlines()
num_large = 0
num_small = 0
for line in message:

  # Read file
  tmp_line = line
  type_tmp,x_tmp,y_tmp,z_tmp,sigma_large,sigma_small,delta_A,delta_B,delta_C,R_wall = tmp_line.split()
  
  # Add
  if int(type_tmp) == 0:
    num_large += 1
  elif int(type_tmp) == 1:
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

particle_types=['D','E']

#####################################
#####################################

###################
### Set up sims ###
###################

# Define simulation device
cpu = device.CPU()

# Create simulation object
sim = Simulation(device=cpu, seed=int(seed))

# Read in
file_name = os.path.join(f'seed_{seed}','compression_runs',f'compression_{ratio_str}.gsd')
sim.create_state_from_gsd(file_name,frame=-1)

###################
###################

###############################
### Define potential params ###
###############################

# Box size
Lx = sim.state.get_snapshot().configuration.box[0]
Lz = sim.state.get_snapshot().configuration.box[2]
plane_z = -Lz/2
R_wall = Lz

# Neighbor list
nl = md.nlist.Cell(buffer=0.4)

# LJ parameters
kbt = 0.8

## Set up integrator
integrator = md.Integrator(dt=0.001)

def lj(r, rmin, rmax, epsilon, sigma, delta):
    V = 4 * epsilon * ( (sigma/(r-delta))**12 - (sigma/(r-delta))**6) - 4*epsilon*((1/(rcut))**12 - (1/(rcut))**6)
    F = -24 * epsilon * (r**6-6*delta*r**5+15*delta**2*r**4-20*delta**3*r**3+15*delta**4*r**2-6*delta**5*r-2*sigma**6+delta**6)*sigma**6/(r-delta)**13
    return (V, F)

# LJ Shape Potential
table = md.pair.Table(nlist=nl)

# Set repulsive interactions
for i in range(2):
  for j in range(2):
    rcut = 2**(1.0/6.0)
    epsilon = 1
    
    size = (sigmas[i]+sigmas[j])/2
    delta = deltas[i+j]

    rmin = 0.8*size
    rmax = rcut*size+delta

    array=np.linspace(rmin,rmax,20000,endpoint=False)
    Utable = []
    Ftable = []

    for r in array:
      V,F=lj(r, rmin, rmax, epsilon, size, delta)
      Utable.append(V)
      Ftable.append(F)

    table.params[(particle_types[i],particle_types[j])] = dict(r_min=rmin, U=Utable, F=Ftable)
    table.r_cut[(particle_types[i],particle_types[j])] = rmax
integrator.forces.append(table)

sphere = [wall.Sphere(radius=R_wall,origin=(0, 0, plane_z))]
shifted_lj_sphere=md.external.wall.ForceShiftedLJ(walls=sphere)

plane = [wall.Plane(normal=(0.0,0.0,1.0),origin=(0.0,0.0,plane_z))]
shifted_lj_plane=md.external.wall.ForceShiftedLJ(walls=plane)

for i in range(2):
  shifted_lj_sphere.params[particle_types[i]] = {"epsilon":1.0, "sigma":sigmas[i]/2, "r_cut":(sigmas[i]/2)*2**(1/6)}
  shifted_lj_plane.params[particle_types[i]] = {"epsilon":1.0, "sigma":sigmas[i]/2, "r_cut":(sigmas[i]/2)*2**(1/6)}

integrator.forces.append(shifted_lj_sphere)
integrator.forces.append(shifted_lj_plane)
###############################
###############################

####################################
### Set up integration and dumps ###
####################################

# Create groups
full = filter.All()
nvt = md.methods.NVT(kT=kbt, filter=full, tau=1.0)
integrator.methods.append(nvt)
sim.operations.integrator = integrator

### Define logger for tps printing ###
logger = logging.Logger(categories=['scalar', 'string'])
logger.add(sim, quantities=['timestep', 'tps'])
class Status():
    def __init__(self, sim):
        self.sim = sim
    @property
    def seconds_remaining(self):
        try:
            return (self.sim.final_timestep - self.sim.timestep) / self.sim.tps
        except ZeroDivisionError:
            return 0
    @property
    def etr(self):
        return str(datetime.timedelta(seconds=self.seconds_remaining))
status = Status(sim)
logger[('Status', 'etr')] = (status, 'etr', 'string')
table = write.Table(trigger=trigger.Periodic(period=int(5E3)),
                          logger=logger)
sim.operations.writers.append(table)
######################################

# Define active force and add to integrator
active = md.force.Active(filter=full)

active1 = 0.5*ratio**2+0.55*ratio-0.05
constant0 = 5*ratio**2-0.5*ratio-5
constant1 = -0.35*ratio**2-0.075*ratio-0.073

active.active_force[particle_types[0]] = (1,Lz,1)
active.active_force[particle_types[1]] = (active1,Lz,1)
integrator.forces.append(active)

constant = md.force.Constant(filter=full)
constant.constant_force[particle_types[0]] = (0,0,constant0)
constant.constant_force[particle_types[1]] = (0,0,constant1)
integrator.forces.append(constant)

# Dumps
directory = os.path.join(f'seed_{seed}','high_dump')
os.makedirs(directory, exist_ok=True)
gsd_name = f'quasicrystal_{ratio_str}.gsd'
ndump = int(5E3)
gsd_writer = write.GSD(filename=os.path.join(directory,gsd_name),
                       trigger=trigger.Periodic(ndump),
                       mode='wb',
                       dynamic=['property','momentum'])
sim.operations.writers.append(gsd_writer)

# Run
sim.run(3E8)

##########################
##########################