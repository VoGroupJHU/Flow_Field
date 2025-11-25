import freud
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import gsd.hoomd
import numpy as np
import pandas as pd
import os
from scipy.signal import find_peaks

seed = 2
fig_directory = f'./rdfs/figures'
restart_directory = f'./seed_{seed}/restarts'
assembly_directory = f'./seed_{seed}/assembly_runs'
crystal_directory = './crystals'
ratios = [15,25,30,50,55,100]
sigma=40
rdf_ratios = {15:1.25, 25:1.25, 30:1.25, 50:0.5, 55:1.75, 100:0.5}
x_lims = {15:[0.6, 3.8], 25:[0.64, 3.9], 30:[0.64, 3.9], 50:[0.65, 3.9], 55:[0.7, 3.7], 100:[0.65, 3.7]}
text_ys = {15:0.03, 25:0.03, 30:0.03, 50:0.03, 55:0.045, 100:0.015}
particle_sets=['BB','SS','BS']
colors = {'BB':'#535353', 'SS':"#038201", 'BS':'#E6AB02', 'All':'#82A610'}
fig_colors={15:'#E6AB02',
            30:'#1B9E90',
            50:'#D95F02',
            55:'#7570B3',
            75:'#D51778',
            100:'#82A610'}
rc_fonts = {
    "text.usetex": True,
    'mathtext.default': 'regular',
    'text.latex.preamble': r'\usepackage{sfmath} \boldmath',
    "font.family":"sans-serif",
    'font.sans-serif':['Calibri'],
    "figure.dpi":300,
    "savefig.dpi":800,
    'font.weight': 'bold'}
plt.rcParams.update(rc_fonts)

def get_frames_box(path,num):
	data = gsd.hoomd.open(name=path, mode='r')
	if num == 'all':
		frames = data
		box = frames[0].configuration.box
	elif num == 1:
		frames = data[-1]
		box = frames.configuration.box
	else:
		frames = data[-num:]
		box = frames[0].configuration.box
	return box,frames

def get_points(frames,types,plane):
	type_data = np.array([frame.particles.typeid for frame in frames])
	pos_data = np.array([frame.particles.position for frame in frames])
	mask = (np.sum(pos_data[..., :2] * pos_data[..., :2], axis=-1) < (480 ** 2)) & (pos_data[..., 2] < plane) & (np.isin(type_data, types))
	return [pos_data[i][mask[i]] for i in range(pos_data.shape[0])]

def plot_rdf(box_arr, points_arr, query_arr, r_max=10, bins=100, label=None, ax=None, peaks=None):
	rdf = freud.density.RDF(bins, r_max)
	[rdf.compute(system=(box_arr, points), query_points=query, reset=False) for (points,query) in zip(points_arr,query_arr)]
	x = rdf.bin_centers
	y = rdf.rdf
	indx_sub = np.where(x > 2.0)
	y = y[indx_sub[0]]
	x = x[indx_sub[0]]
	y = y/y.max()
	idx,heights = find_peaks(y, height=0.06, distance=3)
	peaks_heights = heights['peak_heights']

	if peaks_heights.shape[0] == 0:
		x /= x[y.argmax()]
	else:
		peaks_x = x[idx]
		x /= peaks_x[peaks_heights.argmax()]

	try:
		offset = particle_sets.index(label)*0.75
	except:
		offset = 0

	ax.plot(x, y+offset, c=colors[label], linewidth=2.5)
	if peaks != None:
		peaks_x /= peaks_x[peaks_heights.argmax()]
		peaks_heights = peaks_heights/peaks_heights.max()
		ax.vlines(peaks_x, ymin=offset, ymax=peaks_heights+offset,colors=colors[label],linewidths=2)
		peaks.append((peaks_x,peaks_heights))

	return ax

def plot_rdf_stack(box_arr, points_arr, query_arr, r_max=10, bins=100, label=None, ax=None):
	rdf = freud.density.RDF(bins, r_max)
	num_plots = 10
	indices = np.cumsum(np.geomspace(1,len(points_arr)/2.3,num_plots,dtype=int))
	offset = 0
	for i in indices:
		rdf.compute(system=(box_arr, points_arr[i]), query_points=query_arr[i])
		x = rdf.bin_centers
		y = rdf.rdf
		indx_sub = np.where(x > 2.0)
		y = y[indx_sub[0]]
		x = x[indx_sub[0]]
		y = y/y.max()
		y *= 0.8
		idx,heights = find_peaks(y, height=0.06, distance=3)
		peaks_heights = heights['peak_heights']

		if peaks_heights.shape[0] == 0:
			x /= x[y.argmax()]
		else:
			peaks_x = x[idx]
			x /= peaks_x[peaks_heights.argmax()]

		ax.plot(x, y+offset*0.4, c=colors[label], linewidth=1.2)
		offset += 1
	return ax

# Get crystal peaks
columns = pd.MultiIndex.from_product([ratios[2:-1],particle_sets], names=["Ratio","Particles"])
columns_100 = pd.MultiIndex.from_product([[100],['All']], names=["Ratio","Particles"])
columns = columns.append(columns_100)
peaks = []
r_max = 600
for r in ratios[2:]:
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    data_path = os.path.join(crystal_directory,f"{r}_crystal.gsd")
    system_box, frame = get_frames_box(data_path,1)
    if r != 100:
        particles = {particle_sets[i]:[frame.particles.position[np.isin(frame.particles.typeid, [i])]] for i in range(2)}
        for particle_set in particle_sets:
            if particle_set == 'BS':
                points = particles['BB']
                query = particles['SS']
            else:
                points = particles[particle_set]
                query = [None]

            ax = plot_rdf(system_box, points, query, r_max=r_max, bins=int(r_max*rdf_ratios[r]), label=particle_set, ax=ax, peaks=peaks)
    else:
        points = [frame.particles.position]
        query = [None]
        ax = plot_rdf(system_box, points, query, r_max=r_max, bins=int(r_max*rdf_ratios[r]), label='All', ax=ax, peaks=peaks)
    
    ax.grid(False)
    ax.set_xlim([0, 5])
    ax.tick_params(axis='x', which='major',labelsize=16,top=True,direction='in', width=2.7, length=6.4, pad=7)
    ax.tick_params(axis='y', which='major',labelsize=16,right=True,direction='in', width=2.7, length=6.4, pad=7)
    ax.set_title(fr'$R_\sigma$$=$${r/100}$', y=0.88, fontsize=25)
    [x.set_linewidth(3.2) for x in ax.spines.values()]
    plt.show()

peaks_df = pd.DataFrame(peaks, index=columns)
peaks_df.T.to_csv("rdfs/crystals_peaks.csv")

# Plot RDFs
r_max = 480
for r in ratios:
    print(r)
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    data_path = os.path.join(restart_directory,f"quasicrystal_{r}_restart.gsd")
    system_box, frames = get_frames_box(data_path,500)
    Lz = system_box[2]/(-2)
    system_box[2] *= 2
    if r != 100:
        plane_big = Lz + sigma
        plane_small = Lz + sigma*r/100
        planes = [plane_big,plane_small]
        particles = {particle_sets[i]:get_points(frames,[i],planes[i]) for i in range(2)}
        
        for particle_set in particle_sets[::-1]:
            if particle_set == 'BS':
                points = particles['BB']
                query = particles['SS']
            else:
                points = particles[particle_set]
                query = [None]*len(points)

            offset = particle_sets.index(particle_set)*0.75
            ax = plot_rdf(system_box, points, query, r_max=r_max, bins=int(r_max*rdf_ratios[r]), label=particle_set, ax=ax)
            ax.text(x_lims[r][0]+0.05,offset+text_ys[r],fr'${particle_set}$', c=colors[particle_set], fontsize=11)
            
            if r > 25:
                (x,y) = peaks_df.loc[r,particle_set]
                ax.vlines(x, ymin=offset-0.1, ymax=y/2+offset, colors=colors[particle_set], linewidths=2)
    else:
        points = get_points(frames,[0,1],Lz + sigma)
        query = [None]*len(points)
        ax = plot_rdf(system_box, points, query, r_max=r_max, bins=int(r_max*rdf_ratios[r]), label='All', ax=ax)
        ax.text(x_lims[r][0]+0.05,offset+text_ys[r],fr'$All$', c=colors['All'], fontsize=11)
        (x,y) = peaks_df.loc[r,'All']
        ax.vlines(x, ymin=0-0.067, ymax=y/2, colors=colors['All'], linewidths=2)
    
    ax.set_xticks(np.linspace(0,5,6))
    ax.set_xticks(np.linspace(0,5,26),minor=True)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_ylabel(r'$g(r)$', fontsize=21, rotation=0, va='center')
    ax.set_xlabel(r'$r/$$\sigma$',fontsize=21, rotation=0)
    ax.set_xlim(x_lims[r])
    ax.yaxis.set_label_coords(-0.088, 0.5)
    ax.xaxis.set_label_coords(0.5, -0.08)
    ax.tick_params(axis='both', which='major', labelsize=19, top=True, direction='in', width=2.5, length=6.4, pad=5)
    ax.tick_params(axis='x', which='minor', top=True,direction='in', width=1.2, length=4, pad=7)
    ax.set_title(fr'$R_\sigma$$=$${r/100}$', y=0.88, fontsize=25)
    [x.set_linewidth(3.2) for x in ax.spines.values()]
    fig.patch.set_linewidth(8)
    ax.set_box_aspect(1)
    fig.savefig(os.path.join(fig_directory,f"{r}_rdf.png"),bbox_inches=Bbox([[-0.1, -0.125], [4.7, 4.675]]))
    plt.show()

# Plot stacked RDFs
r = 25
particle_set = 'BB'
restart_path = os.path.join(restart_directory,f"quasicrystal_{r}_restart.gsd")
assembly_path = os.path.join(assembly_directory,f"quasicrystal_{r}.gsd")
system_box, assembly_frames = get_frames_box(assembly_path,'all')
_, restart_frames = get_frames_box(restart_path,'all')
Lz = system_box[2]/(-2)
system_box[2] *= 2
plane_big = Lz + sigma
plane_small = Lz + sigma*r/100
planes = [plane_big,plane_small]
particles = {particle_sets[i]: get_points(assembly_frames,[i],planes[i]) + get_points(restart_frames,[i],planes[i]) for i in range(2)}
points = particles[particle_set]
query = [None]*len(points)

fig, ax = plt.subplots(1, 1, figsize=(5, 5))
ax = plot_rdf_stack(system_box, points, query, r_max=r_max, bins=int(r_max*0.7), label=particle_set, ax=ax)
ax.set_xticks(np.linspace(0,5,6))
ax.set_xticks(np.linspace(0,5,26),minor=True)
ax.set_yticks([])
ax.grid(False)
ax.set_ylabel(r'$g(r)$', fontsize=21, rotation=0, va='center')
ax.set_xlabel(r'$r/$$\sigma$',fontsize=21, rotation=0)
ax.set_xlim(x_lims[r])
ax.yaxis.set_label_coords(-0.088, 0.5)
ax.xaxis.set_label_coords(0.5, -0.08)
ax.tick_params(axis='both', which='major', labelsize=19, top=True, direction='in', width=2.5, length=6.4, pad=5)
ax.tick_params(axis='x', which='minor', top=True,direction='in', width=1.2, length=4, pad=7)
[x.set_linewidth(3.2) for x in ax.spines.values()]
fig.patch.set_linewidth(8)
ax.set_box_aspect(1)
fig.savefig(os.path.join(fig_directory,f"{r}_rdf_stack_{particle_set}.png"),bbox_inches=Bbox([[-0.1, -0.125], [4.7, 4.675]]))
plt.show()