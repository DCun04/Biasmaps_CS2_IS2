import pyproj
import netCDF4 as nc
from pyproj import Transformer
from astropy.time import Time
import h5py
import glob2 as glob
import numpy as np
from pathlib import Path
from joblib import Parallel, delayed
import dask.dataframe as dd
import pandas as pd
from scipy import spatial
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

def gps2dyr(time):
    """Converte GPS time to decimal years."""
    return Time(time, format='gps').decimalyear

def orbit_type(time, lat, tmax=1):
    """Separate tracks into ascending and descending.
    
    Defines tracks as segments with time breaks > tmax,
    and tests whether lat increases or decreases w/time.
    """
    tracks = np.zeros(lat.shape)  # generate track segment
    tracks[0:np.argmax(np.abs(lat))] = 1  # set values for segment
    is_asc = np.zeros(tracks.shape, dtype=bool)  # output index array

    # Loop trough individual secments
    for track in np.unique(tracks):
    
        i_track, = np.where(track == tracks)  # get all pts from seg
    
        if len(i_track) < 2: continue
    
        # Test if lat increases (asc) or decreases (des) w/time
        i_min = time[i_track].argmin()
        i_max = time[i_track].argmax()
        lat_diff = lat[i_track][i_max] - lat[i_track][i_min]
    
        # Determine track type
        if lat_diff > 0:  is_asc[i_track] = True
    
    return is_asc


def transform_coord(proj1, proj2, x, y):
    """Transform coordinates from proj1 to proj2 (EPSG num).

    Example EPSG projections:
        Geodetic (lon/lat): 4326
        Polar Stereo AnIS (x/y): 3031
        Polar Stereo GrIS (x/y): 3413
    """
    # Set full EPSG projection strings
    proj1 = pyproj.Proj("EPSG:"+str(proj1))
    proj2 = pyproj.Proj("EPSG:"+str(proj2))
    return pyproj.transform(proj1, proj2, x, y)  # convert

def inv_transform_coord(proj1, proj2, x, y,direction):
    transformer=pyproj.Transformer.from_crs(crs_from="EPSG:"+str(proj1), crs_to="EPSG:"+str(proj2))

    return transformer.transform(x,y,direction=direction)


def split_beam_file_ind(date_ranges_list, data_home, group=['/gt1l', '/gt1r', '/gt2l', '/gt2r', '/gt3l', '/gt3r']):
    is2_file_index=[]
    for date_range in date_ranges_list:
        is2_files=[]
        for filename in list(data_home.glob('*.h5')):
            if filename.as_posix()[17:25] in date_range:
                for g in group:
                    is2_files.append(str(filename.as_posix()[:-3]+'_'+g[1:]+'.h5'))
        is2_file_index+=[is2_files]
    return is2_file_index


def read_atl06(fname, outdir='data', bbox=None):
    """Read one ATL06 file and output 6 reduced files. 
    
    Extract variables of interest and separate the ATL06 file 
    into each beam (ground track) and ascending/descending orbits.

    bbox = (xmin, xmax, ymin, ymax)
    """

    # Each beam is a group
    group = ['/gt1l', '/gt1r', '/gt2l', '/gt2r', '/gt3l', '/gt3r']

    # Loop trough beams
    for k, g in enumerate(group):
    
        #-----------------------------------#
        # 1) Read in data for a single beam #
        #-----------------------------------#
        
        data = {}
    
        try:
            # Load vars into memory (include as many as you want)
            with h5py.File(fname, 'r') as fi:
                
                data['lat'] = fi[g+'/land_ice_segments/latitude'][:]
                data['lon'] = fi[g+'/land_ice_segments/longitude'][:]
                data['h_li'] = fi[g+'/land_ice_segments/h_li'][:]
                data['s_li'] = fi[g+'/land_ice_segments/h_li_sigma'][:]
                data['t_dt'] = fi[g+'/land_ice_segments/delta_time'][:]
                data['q_flag'] = fi[g+'/land_ice_segments/atl06_quality_summary'][:]
                
                
                rgt = fi['/orbit_info/rgt'][:]                           # single value
                t_ref = fi['/ancillary_data/atlas_sdp_gps_epoch'][:]     # single value
                beam_type = fi[g].attrs["atlas_beam_type"].decode()      # strong/weak (str)
                spot_number = fi[g].attrs["atlas_spot_number"].decode()  # number (str)
                
        except:
            print('skeeping group:', g)
            print('in file:', fname)
            continue
            
        #---------------------------------------------#
        # 2) Filter data according region and quality #
        #---------------------------------------------#
        
        # Reproject data Geodetic lon/lat -> Polar Stereo x/y
        x, y = transform_coord(4326, 3413, data['lat'], data['lon'])
        data['x'] = x
        data['y'] = y

        # Select a region of interest
        if bbox:
            xmin, xmax, ymin, ymax = bbox
            bbox_mask = (data['x'] >= xmin) & (data['x'] <= xmax) & \
                        (data['y'] >= ymin) & (data['y'] <= ymax)
        else:
            bbox_mask = np.ones_like(data['y'], dtype=bool)  # get all
            
        # Only keep good data (quality flag + threshold + bbox)
        mask = (data['q_flag'] == 0) & (np.abs(data['h_li']) < 10e3) & (bbox_mask == 1)
        
        # If no data left, skeep
        if not any(mask): continue
        
        # Update data variables
        for k, v in data.items(): data[k] = v[mask]
            
        #----------------------------------------------------#
        # 3) Convert time, separate tracks, reproject coords #
        #----------------------------------------------------#
        
        # Time in GPS seconds (secs sinde Jan 5, 1980)
        t_gps = t_ref + data['t_dt']

        # Time in decimal years
        t_year = gps2dyr(t_gps)

        # Determine orbit type
        is_asc = orbit_type(t_year, data['lat'])
        
        
        data['t_gps'] = t_gps
        data['t_year'] = t_year
        data['is_asc'] = is_asc
        
        #-----------------------#
        # 4) Save selected data #
        #-----------------------#
        
        # Define output dir and file
        outdir = Path(outdir)    
        fname = Path(fname)
        outdir.mkdir(exist_ok=True)
        outfile = outdir / fname.name.replace('.h5', '_' + g[1:] + '.h5')
        
        # Save variables
        with h5py.File(outfile, 'w') as fo:
            for k, v in data.items(): 
                try:
                    fo[k] = v
                except:
                    pass
            
            





def load_cs2_gdf(fi):
    cs2ds=nc.Dataset(fi)

    #choose parameters
    lat_poca=cs2ds['lat_poca_20_ku'][:]
    lon_poca=cs2ds['lon_poca_20_ku'][:]
    lat_nadir=cs2ds['lat_20_ku'][:]
    lon_nadir=cs2ds['lon_20_ku'][:]
    time_cs=cs2ds['time_20_ku'][:]
    h3=cs2ds['height_3_20_ku'][:]
    backscat3=cs2ds['sig0_3_20_ku'][:]
    peakiness=cs2ds['peakiness_20_ku'][:]
    lew=cs2ds['retracker_output_4_20_ku'][:]
    qflag=cs2ds['flag_quality_20_ku'][:]
    retrackflag=cs2ds['flag_retracker_20_ku'][:]
    qretr3=cs2ds['retracker_3_quality_20_ku'][:]


    #transformer
    transformer=pyproj.Transformer.from_crs(crs_from="EPSG:4326", crs_to="EPSG:3413")
    X_poca, Y_poca=[transformer.transform(x_in,y_in, direction='FORWARD')[0] for x_in, y_in in zip(lat_poca,lon_poca)], [transformer.transform(x_in,y_in, direction='FORWARD')[1] for x_in, y_in in zip(lat_poca,lon_poca)]
    X_nadir, Y_nadir=[transformer.transform(x_in,y_in,direction='FORWARD')[0] for x_in, y_in in zip(lat_nadir,lon_nadir)], [transformer.transform(x_in,y_in,direction='FORWARD')[1] for x_in, y_in in zip(lat_nadir,lon_nadir)]

    

    #dict for dataframe
    d={"t_CS":time_cs, "X_poca": X_poca, "Y_poca": Y_poca, "X_nadir": X_nadir, "Y_nadir": Y_nadir, "CS_h_r3": h3, "backscatter": backscat3,
        "peakiness": peakiness, "lew": lew, "qflag": qflag, "retrackflag": retrackflag, "retrack_quality": qretr3}
    
    csdf=pd.DataFrame(data=d)

    csdf["nadir_dist"] = [np.sqrt((x_p-x_n)**2+(y_p-y_n)**2) for x_p,x_n,y_p,y_n in zip(X_poca,X_nadir,Y_poca,Y_nadir)]

            

    
    # # Errors in height are flagged using bit 1024:
    bit_no = 1024
    # mask_heighterror = [get_bit(int(qflag[i]),bit_no) for i in range(len(qflag))]
    # mask_heighterror = np.array(mask_heighterror)
    mask_heighterror = np.where(np.bitwise_and(qflag, bit_no),1,0)
    csdf["mask_heighterror"]=mask_heighterror    

    # # Also removing data with across-track angle error (in bit 4):
    bit_no = 16
    # mask_xtrackangle = [get_bit(int(qflag[i]),bit_no) for i in range(len(qflag))]
    # mask_xtrackangle = np.array(mask_xtrackangle)
    mask_xtrackangle =  np.where(np.bitwise_and(qflag, bit_no),1,0)
    csdf["mask_xtrackangle"]=mask_xtrackangle
    

    # #Removing retrack errors
    bit_no = 1
    # mask_retrack_3 = [get_bit(int(retrackflag[i]),bit_no) for i in range(len(retrackflag))]
    # mask_retrack_3 = np.array(mask_retrack_3)
    mask_retrack_3 = np.where(np.bitwise_and(retrackflag, bit_no),1,0)
    csdf["mask_retrackflag"]=mask_retrack_3

    #remove 4096 (lew??)
    bit_no = 4096
    mask_height_1_error=np.where(np.bitwise_and(qflag, bit_no),1,0)
    csdf["mask_height_1_error"]=mask_height_1_error
    
    
    # csdf=csdf.query('mask_retrackflag == False')
    # csdf=csdf.query('mask_heighterror == False')
    # csdf=csdf.query('mask_xtrackangle == False')
    # csdf=csdf.query('mask_coherence == False')
    csdf=csdf.query('mask_retrackflag == 0')
    csdf=csdf.query('mask_heighterror == 0')
    csdf=csdf.query('mask_xtrackangle == 0')
    csdf=csdf.query('mask_height_1_error == 0')

    # #filter points for distance
    csdf = csdf.query('0 < nadir_dist < 15000')
    
    

    

    csdf=csdf.reset_index(drop=True)

    return csdf


def read_h5(fname, vnames=[]):
    """Read a list of vars [v1, v2, ..] -> 2D."""
    with h5py.File(fname, 'r') as f:
        return np.column_stack([f[v][()] for v in vnames])
    
def get_ATL06_filtered(outdir,files,njobs,bbox):
    outdir.mkdir(exist_ok=True)


    if njobs == 1:
        print('running in serial ...')
        [read_atl06(f, outdir, bbox) for f in files]

    else:
        print('running in parallel (%d jobs) ...' % njobs)
        from joblib import Parallel, delayed
        Parallel(n_jobs=njobs, verbose=5)(delayed(read_atl06)(f, outdir, bbox) for f in files)


def nn_search(current_i,stop_index,file_directory, filename_list, nn_dfs, files):
    if current_i >= stop_index:
            return

    ## Make cs dataframe
    cs2_df=load_cs2_gdf(files)

    ## is dataframe
    vnames = ['x', 'y', 'h_li', 't_gps']

    is2_data_list=[]


    for files in filename_list[current_i]:
        file_path=file_directory / files
        try:
            with h5py.File(file_path, "r") as f:
                    x_coords=f['x'][:]
                    y_coords=f['y'][:]
                    heights=f['h_li'][:]
                    t_gps=f['t_gps'][:]

                    is2_data_list.append(pd.DataFrame({
                        "t_IS": t_gps,
                        "X_IS": x_coords,
                        "Y_IS": y_coords,
                        "h_IS": heights
                    }))
        
        except:
            print(f'filename: {file_path} not found')

    #Combine files
    is2_df=pd.concat(is2_data_list, ignore_index=True)

    ## Nearest neighbour search
    is2_tree=spatial.KDTree(np.vstack((is2_df["X_IS"],is2_df["Y_IS"])).T)

    cs_points=np.vstack((cs2_df["X_poca"],cs2_df["Y_poca"])).T

    dd, ii = is2_tree.query(cs_points)

    is_nn=is2_df.iloc[ii].reset_index()
    nn_df=cs2_df.join(is_nn)
    nn_df["nn_dist"]=dd

    #filter according to distance
    nn_df=nn_df.query("nn_dist < 100")

    #drop irrelevant columns
    nn_df.drop(columns=['X_nadir', 
                        'Y_nadir', 
                        'retrackflag', 
                        'nadir_dist', 
                        'mask_heighterror', 
                        'mask_xtrackangle', 
                        'mask_retrackflag', 
                        'retrack_quality', 
                        'mask_retrackflag', 
                        'mask_height_1_error'])

    nn_dfs.append(nn_df) 
            
