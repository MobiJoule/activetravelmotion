from script.analysis.energy_analysis import bike_motion_energy, write_bike_trip_detail
from script.clean import clean_trip
from script.database import database
from script.database.dtumobilitysurvey.load import load_dtumobilitysurvey
from tqdm import tqdm
import pandas as pd
import geopandas as gpd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

from script.energy.energy import bike_energy
from script.matching.results import load_matching_results, get_paths

# Specify database
load_dtumobilitysurvey()
load_matching_results('result/matching/all_bike_trips_result.gpkg', id_lookup=database.create_id_lookup())
users = database.get_users()
storyline = database.get_storylines()

### PROCESS ALL TRIPS AT ONCE ###
paths = get_paths()
trips_without_loops = paths[~paths['has_loop']].index
trips_with_loops = paths[paths['has_loop']].index

trajectory_list = [bike_motion_energy(trip_id) for trip_id in tqdm(trips_without_loops, desc='Smoothing matched trips')]
trajectories = gpd.GeoDataFrame(pd.concat(trajectory_list, keys=trips_without_loops),crs=paths.crs)

# Get user_id from storyline, and make top-level index
trajectories['user_id'] = (storyline['user_id'].loc[trajectories.index.get_level_values('id')]).to_numpy()
trajectories['user_maximum_speed'] = trajectories.groupby('user_id')['speed'].transform('max')
trajectories['trip_maximum_speed'] = trajectories.groupby('id')['speed'].transform('max')
trajectories['trip_minimum_speed'] = trajectories.groupby('id')['speed'].transform('min')

# Add user data
trajectories = (trajectories
                .merge(users[['handset','weight_kg','age','gender','invite_code']], left_on = 'user_id', right_index=True)
                .drop(columns=['c1_pos','c2_pos','c1_dist','c2_dist','dist_traj','dist_net','angle1','offset','diff_angle1',
                               'rt_angle','dist_rm','dist_net_short','shortening_factor','s','s_short','pos1','pos2','pos1_var',
                               'pos2_var','speed_var','acceleration_raw','acceleration_var','position_output']))

# Save as parquet
trajectories.to_parquet("tmp/dtumobilitysurvey_bike_30Nov2025")

# Additional stuff for plotting
trajectories['bad_trip'] = (trajectories['trip_maximum_speed'] >= 10.0) | (trajectories['trip_minimum_speed'] < -2.)
trajectories['speed2'] = np.maximum(trajectories['speed'],0.)
trajectories['mmet2'] = np.minimum(trajectories['mmet'],40.)
trajectories['mmet3'] = trajectories.groupby(level=0)['mmet2'].rolling(window=10, center=True, min_periods=10).mean().reset_index(level=0,drop=True)
trajectories['power_human2'] = np.minimum(trajectories['power_human'],600.)
trajectories['power_human3'] = trajectories.groupby(level=0)['power_human2'].rolling(window=10, center=True, min_periods=10).mean().reset_index(level=0,drop=True)
trajectories = trajectories.reset_index()

# Filter bad records for plot
plot_data = trajectories[~trajectories['bad_trip'] &
                         (trajectories['t'] > 30.) &
                         (trajectories['t_rev'] < -30.) &
                         (trajectories['speed2'] >= 1.)].copy()


user_details = plot_data.reset_index().groupby('user_id').agg(
    max_speed = ('speed','max'),
    mean_power = ('power_human3','mean'),
    median_speed = ('speed2','median'),
    wp_count = ('t','count'),
    trip_count = ('id','nunique'),
)
user_details = user_details.join(database.get_users()[['email','handset','registration_code','age','gender','weight_kg']])
user_details['gender2'] = np.where(user_details['gender'] == "Mand","M","F")
user_details['user_id2'] = (user_details['age'].astype(int).astype(str) + " " + user_details['gender2'])
user_details.sort_values('wp_count',ascending=False,inplace=True)

# Create box plots of mMET values
sample_users = user_details['user_id'][:8]
sample_users2 = user_details['user_id2'][:8]
sample_trajectories = plot_data[plot_data['user_id'].isin(sample_users)]
sample_trajectories = sample_trajectories.merge(user_details[['user_id','user_id2']],on = 'user_id')

#### ALTERNATE VERSION USING FIRST/SECOND DISTANCE DIFFERENCING ####
def process_trip_alt(trip_id):
    trip = clean_trip(trip_id)
    trip['speed'] = trip['ds'] / trip['dt']
    trip['acceleration'] = trip['speed'].diff() / trip['dt']
    trip['t_rev'] = -1 * trip['t'][::-1]
    trip = trip.join(bike_energy(trip, detailed=True, slope_var_name=None))
    return trip

trajectory_list_alt = [process_trip_alt(trip_id) for trip_id in tqdm(trips_without_loops, desc='Alternate trips...')]
trajectories_alt = pd.concat(trajectory_list_alt, keys=trips_without_loops)

trajectories_alt['user_id'] = (storyline['user_id'].loc[trajectories_alt.index.get_level_values('id')]).to_numpy()
trajectories_alt['user_maximum_speed'] = trajectories_alt.groupby('user_id')['speed'].transform('max')
trajectories_alt['trip_maximum_speed'] = trajectories_alt.groupby('id')['speed'].transform('max')
trajectories_alt['trip_minimum_speed'] = trajectories_alt.groupby('id')['speed'].transform('min')
trajectories_alt['bad_trip'] = (trajectories_alt['trip_maximum_speed'] >= 10.0)
trajectories_alt['speed2'] = np.maximum(trajectories_alt['speed'],0.)
trajectories_alt['mmet2'] = np.minimum(trajectories_alt['mmet'],40.)
trajectories_alt['mmet3'] = trajectories_alt.groupby(level=0)['mmet2'].rolling(window=10, center=True, min_periods=10).mean().reset_index(level=0,drop=True)
trajectories_alt['power_human2'] = np.minimum(trajectories_alt['power_human'],600.)
trajectories_alt['power_human3'] = trajectories_alt.groupby(level=0)['power_human2'].rolling(window=10, center=True, min_periods=10).mean().reset_index(level=0,drop=True)
trajectories_alt = trajectories_alt.reset_index()

plot_data_alt = trajectories_alt[trajectories_alt['id'].isin(plot_data['id'].unique()) &
                         (trajectories_alt['t'] > 30.) &
                         (trajectories_alt['t_rev'] < -30.) &
                         (trajectories_alt['speed2'] >= 1.)].copy()


# Create box plots of mMET values
sample_trajectories_alt = plot_data_alt[plot_data_alt['user_id'].isin(sample_users)]
sample_trajectories_alt = sample_trajectories_alt.merge(user_details[['user_id','user_id2']],on = 'user_id')

df_plot = pd.concat([sample_trajectories_alt.assign(type='baseline'),
                     sample_trajectories.assign(type='modelled')],ignore_index=True)

# Violin plots
fig, axes = plt.subplots(
    ncols=2,
    figsize=(7, 10),
    sharey=True   # important: same users aligned
)

# --- SPEED ---
sns.violinplot(
    data=df_plot,
    y='user_id2',
    x='speed2',
    hue='type',
    order=sample_users2,
    split=False,
    palette='Set2',
    ax=axes[0]
)

axes[0].set_xlim(-1, 11)
axes[0].set_xlabel("speed (m/s)", fontsize=14)
axes[0].set_ylabel("user (age + gender)", fontsize=14)

# --- ACCELERATION ---
sns.violinplot(
    data=df_plot,
    y='user_id2',
    x='acceleration',
    hue='type',
    order=sample_users2,
    split=False,
    palette='Set2',
    ax=axes[1]
)

axes[1].set_xlim(-0.75, 0.75)
axes[1].set_xlabel("acceleration (m/s²)", fontsize=14)
axes[1].set_ylabel("")

# Remove duplicate legend from second plot
axes[0].get_legend().remove()

# Keep only one legend
axes[1].legend(
    title=None,
    loc="upper right",
    frameon=True
)

plt.yticks(rotation=90)
plt.tight_layout()
plt.savefig("result/papers/agile/speeds_acceleration.png")
plt.show()

# Speed only
# df_plot = sample_trajectories_alt.reset_index().assign()
plt.figure(figsize=(5, 11))  # increase height if many users
ax = sns.violinplot(
    data=df_plot,
    y='user_id2',   # user_id on y-axis
    x='speed',     # speed on x-axis
    hue='type',
    order=sample_users2,
    palette="Set2",
    split=False
)

plt.yticks(rotation=90)
ax.set_xlabel("Speed (m/s)", fontsize=14)
ax.set_ylabel("User (age + gender)", fontsize=14)
ax.set_xlim(-1,11)
plt.tight_layout()
plt.savefig("result/papers/agile/speeds.png")
plt.show()

# Acceleration only
plt.figure(figsize=(5, 11))  # increase height if many users
ax = sns.violinplot(
    data=df_plot,
    y='user_id2',
    x='acceleration',
    hue='type',
    order=sample_users2,
    palette="Set2",
    split=False
)

plt.yticks(rotation=90)
ax.set_xlabel("acceleration (m/s²)", fontsize=14)
ax.set_ylabel("user (age + gender)", fontsize=14)
ax.set_xlim(-0.75,0.75)
plt.tight_layout()
plt.savefig("result/papers/agile/acceleration.png")
plt.show()


# Box plots of power (not included in final paper)
df_plot = sample_trajectories_alt.reset_index()

plt.figure(figsize=(5, 6))  # increase height if many users
ax = sns.boxplot(
    data=df_plot,
    y='user_id2',   # user_id on y-axis
    x='power_human3',     # speed on x-axis
    orient='h',    # horizontal orientation
    showfliers=False,
    order=sample_users2
)

plt.yticks(rotation=90)
plt.tight_layout()
ax.set_xlabel("Power (J/s)", fontsize=14)
ax.set_ylabel("User (age + gender)", fontsize=14)
plt.savefig("result/papers/agile/power.png")
plt.show()