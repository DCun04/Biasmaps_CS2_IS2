import os
from pathlib import Path
import scipy.stats as stats
import pandas as pd
import numpy as np
import skgstat as skg
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import rasterio as rstio
import warnings
import gstatsim as gs
warnings.filterwarnings('ignore')
skg.plotting.backend('matplotlib')

slope_DEM=rstio.open('./slope_clipped_mosaic2.tif')

grid_df=pd.read_csv('./grid_coords',header=0)


df_path=Path("./filtered_csvs/standardised")


dfs=[pd.read_csv(f'./filtered_csvs/standardised/{file}',header=0) for file in os.listdir(df_path)]
print(dfs[0].head())

naming={}

for i,filename in enumerate(os.listdir(df_path)):
    naming[i]=filename[2:19]
    

def ordinary_kriging(df:pd.DataFrame, grid_df:pd.DataFrame,number:int,name:dict):
    
    
    coords=df[['X_poca','Y_poca']].to_numpy()
    field=df['dh_stand'].to_numpy()

    #Define bins and estimate the variogram of the field
    maxlag = 100000
    n_lags =110
    
    V1 = skg.Variogram(coords, field, bin_func='even', n_lags=n_lags, maxlag=maxlag, normalize=False, use_nugget=True)
    V1.model='matern'
    vario_params=V1.describe(short=True)
    
    #Vario parameters
    azimuth=0
    if vario_params['nugget'] < 0.1:
        nugget=0.1
    else:
        nugget=vario_params['nugget']
    
    # the major and minor ranges are the same in this example because it is isotropic
    major_range = vario_params['effective_range']
    minor_range = vario_params['effective_range']
    sill = vario_params['sill']
    vtype = 'Matern'
    smoothness=vario_params['smoothness']
    
    # save variogram parameters as a list
    vario = [azimuth, nugget, major_range, minor_range, sill, vtype,smoothness]

    #kriging
    res=500
    xmin, xmax, ymin, ymax = np.min(grid_df['x']), np.max(grid_df['x']), np.min(grid_df['y']), np.max(grid_df['y'])
    
    Pred_grid_xy = gs.Gridding.prediction_grid(xmin, xmax, ymin, ymax, res)
    k=50 #number of neighbouring points used to estimate
    rad=100000
    est_OK, var_OK= gs.Interpolation.okrige(Pred_grid_xy, dfs[0], 'X_poca', 'Y_poca', 'dh_stand', k, vario, rad, quiet = True)

    # reverse normal score transformation
    var_OK[var_OK < 0] = 0; # make sure variances are non-negative
    std_OK = np.sqrt(var_OK) # convert to standard deviation (this should be done before back transforming!!!)

    # reshape
    est = est_OK.reshape(-1,1)
    std = std_OK.reshape(-1,1)
    
    kriging_field=np.hstack((Pred_grid_xy,est,std))
    krig_df=pd.DataFrame(kriging_field, columns=['X','Y','dh_stand','est'])
    
    krig_df.to_csv(f'./krige_output/{name[number]}_field.csv',index=False)
    


    
    
Parallel(n_jobs=13)(delayed(ordinary_kriging)(df,grid_df=grid_df,number=i,name=naming) for i,df in enumerate(dfs))
