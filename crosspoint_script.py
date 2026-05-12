import os
import sys
import netCDF4 as nc
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import glob2 as glob
import shapely.geometry as shgm
import shapely as shp
import h5py
import pyproj
from pathlib import Path
from joblib import Parallel, delayed
import dask.dataframe as dd
from filter_functions import get_ATL06_filtered, inv_transform_coord, split_beam_file_ind, nn_search,load_cs2_gdf
from scipy import spatial
import rasterio as rstio
from itertools import chain

### Parameters

start_date=sys.argv[1] #Start date from input in bsub statement 
end_date=sys.argv[2] #End date from input in bsub statement

time_range_nn='7' #Time range to search for nearest neigbour amongst
time_range_periods=15 #2 times time range + 1

bbox_DEM=[-202000.0, 250000.0, -1544500.0, -1170000.0] #bbox (xmin,xmax,ymin,ymax) taken from DEM bounds 

#Data directories
data_home_CS= Path("./CS2_data")


data_home_is2 = Path('.')

DEM=rstio.open('./arcticdem_clipped2_mosaic.tif')



#Output directories
split_beam_outdir=Path('./ATL06_filtered_data/dec_2021-feb_2022')




ncells=4 #number of requested cells for parallelization





### Script to run

CS_files_list=[]
CSdates=[]



for filename in os.listdir(data_home_CS):
    basename, ext = os.path.splitext(filename)
    if ext != '.nc':
        continue
    date=int(filename[19:27])
    if date >= start_date and date <= end_date:
        CS_files_list.append('./CS2_data/'+filename)
        CSdates.append(pd.to_datetime(date, format='%Y%m%d'))

date_ranges_list=[]
for dates in CSdates:
    date_ranges_list+=[pd.date_range(dates-pd.to_timedelta(f'{time_range_nn} days'), periods=time_range_periods, freq='D').strftime('%Y%m%d').to_list()]


#create list of relevant is2 files for each cs2 file
is2_split_beam_files=split_beam_file_ind(date_ranges_list,data_home=data_home_is2) #Includes group designations on end



#simplify above to avoid loading copies
strictly_files=list(chain.from_iterable(is2_split_beam_files))


strictly_files=list(set(strictly_files))

try:
	non_split=[data_home_is2 / f"{x[:-8]+'.h5'}" for x in strictly_files] #Removes group designations
except:
	print('issue with non_split')
	
#Filter IS2 data

get_ATL06_filtered(outdir=split_beam_outdir, files=non_split, njobs=ncells, bbox=bbox_DEM)



##Pre-nearest neighbor

#finds stop point, first empty, if none are empty, then stop index is the last
if [] in is2_split_beam_files:
    stop_index=is2_split_beam_files.index([])
else:
    stop_index = len(is2_split_beam_files)-1


## nearest neighbor
nn_dfs=[]

if [] in is2_split_beam_files:
    stop_index=is2_split_beam_files.index([])
else:
    stop_index = len(is2_split_beam_files)-1

nn_dfs=[]
filtered_is2_dir=split_beam_outdir


for i,files in enumerate(CS_files_list):
    if i >= stop_index:
         break
    
    ## Make cs dataframe
    cs2_df=load_cs2_gdf(files)

    ## is dataframe
    vnames = ['x', 'y', 'h_li', 't_gps']

    is2_data_list=[]
    
   
    for files_name in is2_split_beam_files[i]:
        file_path=filtered_is2_dir.joinpath(Path(files_name))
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
    nn_df=nn_df.query("nn_dist < 50")

    #drop irrelevant columns
    nn_df=nn_df.drop(columns=['X_nadir', 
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



#Parallel(n_jobs=ncells)(delayed(nn_search)(current_i=i,
#                                           stop_index=stop_index,
#                                           file_directory=split_beam_outdir,
#                                           filename_list=is2_split_beam_files, 
#                                           nn_dfs=nn_dfs,files=files) for i,files in enumerate(CS_files_list))


#concatenate dataframes
nn_df=pd.concat(nn_dfs)

nn_df['t_CS']=pd.to_datetime(nn_df['t_CS'],unit='s',origin='2000-01-01')
nn_df['t_IS']=pd.to_datetime(nn_df['t_IS'],unit='s',origin='1980-01-06')


CS_coords=[(x,y) for x, y in zip(nn_df['X_poca'], nn_df['Y_poca'])]
IS_coords=[(x,y) for x, y in zip(nn_df['X_IS'], nn_df['Y_IS'])]


#Remove DEM
nn_df['CS_h_DEM'] = nn_df['CS_h_r3'] - [x[0] for x in rstio.sample.sample_gen(DEM,CS_coords,masked=False)]
nn_df['IS_h_DEM'] = nn_df['h_IS'] - [x[0] for x in rstio.sample.sample_gen(DEM,IS_coords,masked=False)]

nn_df=nn_df.query('CS_h_DEM < 10000')
nn_df=nn_df.query('IS_h_DEM < 10000')

nn_df['dh']=nn_df['IS_h_DEM']-nn_df['CS_h_DEM']

#Save time difference
nn_df['dt']=abs(nn_df["t_CS"]-nn_df["t_IS"])

nn_df.to_csv(f'./point_csvs/{start_date}_{end_date}_crosspoints.csv',index=False)
