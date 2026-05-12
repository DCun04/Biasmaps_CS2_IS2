import os
from pathlib import Path
import scipy.stats as stats
import pandas as pd
import numpy as np
import skgstat as skg
import gstools as gs
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio as rstio
import warnings
warnings.filterwarnings('ignore')
skg.plotting.backend('matplotlib')

def spatial_filter(x, y, z, dx, dy, sigma=5.0, sigma_type='MAD'):
    """
    Cleaning of spatial data by using a spatial filter. Outliers, i.e.
    observations with values outside a certain sigma-limit (based on local
    variability) is replaced by nan.
    """
    x = np.array(x)
    y = np.array(y)
    z = np.array(z)

    # Grid dimensions:
    Nn = int((np.abs(y.max() - y.min())) / dy) + 1
    Ne = int((np.abs(x.max() - x.min())) / dx) + 1

    # Bin data:
    f_bin = stats.binned_statistic_2d(x, y, z, bins=(Ne,Nn))

    # Get bin numbers for the data:
    index = f_bin.binnumber
    # Unique indexes:
    ind = np.unique(index)

    # Create output
    zo = z.copy()
    outlier_indices = []
   
    # Number of unique indices:
    for i in range(len(ind)):

        # Index for each bin:
        idx, = np.where(index == ind[i])

        # Get data:
        zb = z[idx]
        # Make sure we have enough
        if len(zb[~np.isnan(zb)]) == 0:
            continue

        # Compute relative to the median of values:
        zb_median = np.nanmedian(zb)
        dh = zb - zb_median
       
        # Identify outliers:
        if sigma_type == 'MAD':
            # Median absolute deviation, with scaling to resemble "std" of a normal
            # distribution:
            dh_median = np.nanmedian(zb) # 0??          
            dh_mad_norm = 1.4826* np.nanmedian(np.abs(zb-dh_median))

            foo = np.abs(dh) > sigma * dh_mad_norm
           
        elif sigma_type == 'STD':
            # Using regular normal std:
            foo = np.abs(dh) > sigma * np.nanstd(dh)
       
        else:
            raise ValueError("sigma_type must be 'MAD' or 'STD'")
       
       
        # Record outlier indices:
        outlier_indices.extend(idx[foo])

        # Set to nan-value
        zb[foo] = np.nan

        # Replace data:
        zo[idx] = zb
       
    # Return filtered array
    return zo, np.array(outlier_indices)


def get_df( path,season, year=None):
    filelist=[]
    if season == 'spring':
        date="0301"
    elif season == 'summer':
        date="0601"
    elif season == 'autumn':
        date="0901"
    elif season == 'winter':
        date="1201"

    if year==None:
        for filename in os.listdir(path):
            basename, ext = os.path.splitext(filename)
            if ext != '.csv':
                continue
            if filename[4:8] == date:
                filelist.append(filename)
    else:
        fulldate=year+date
        for filename in os.listdir(path):
            basename, ext = os.path.splitext(filename)
            if ext != '.csv':
                continue
            if filename[0:8] == fulldate:
                filelist.append(filename)

    df = pd.concat((pd.read_csv(path / f,header=0) for f in filelist), ignore_index=True)
    
    return df






### Parameters
season='summer'
path= Path("./point_csvs")





### Script to run
df=get_df(path=path,season=season)
slope_DEM=rstio.open('./slope_clipped_mosaic2.tif')



#define parameters
CS_coords=[(x,y) for x, y in zip(df['X_poca'], df['Y_poca'])]
df['slope']=[x[0] for x in rstio.sample.sample_gen(slope_DEM,CS_coords,masked=False)]

df=df.query['slope != 999999']


#Outlier detection
x_df,y_df, dh_df =df['X_poca'], df['Y_poca'], df['dh']
dh_outliers, ind_outliers=spatial_filter(x_df, y_df, dh_df, dx=50000, dy=50000)

df['dh']=dh_outliers

df_no_outliers=df.dropna(axis=0)

df_no_outliers['bin']=pd.cut(df_no_outliers['slope'],bins=10,labels=False)

binned_means=[]
binned_std=[]
binned_mean_slope=[]
for i in range (10):
    binned_means+=[np.mean(df_no_outliers.query('bin == @i')['dh'])]
    binned_std+=[np.std(df_no_outliers.query('bin == @i')['dh'])]
    binned_mean_slope+=[np.mean(df_no_outliers.query('bin == @i')['slope'])]



def mean_dh(s, mean_slope=binned_mean_slope, dh_var=binned_means):
    x=np.array(mean_slope)
    y=np.array(dh_var)

    a,b=np.polyfit(x, y, 1) 
    

    return b+a*s, a, b

def sigma(s, mean_slope=binned_mean_slope, dh_var=binned_std):
    x=np.array(mean_slope)
    y=np.array(dh_var)

    a,b=np.polyfit(x, y, 1) 

    return b+a*s, a, b

mean_dh_fit=np.array([mean_dh(df_no_outliers['slope'])[1], mean_dh(df_no_outliers['slope'])[2]])
sigma_fit=np.array([sigma(df_no_outliers['slope'])[1], sigma(df_no_outliers['slope'])[2]])


np.savetxt(f'{season}_mean_dh.in', mean_dh_fit, delimiter=',')
np.savetxt(f'{season}_sigma.in', sigma_fit, delimiter=',')

#df_no_outliers['dh_stand']=(df_no_outliers['dh']-mean_dh(df_no_outliers['slope'])[0])/sigma(df_no_outliers['slope'])[0]


#df_no_outliers.to_csv(f"./standardised_csvs/{season}standardised.csv",index='False')

