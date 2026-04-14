from script.clean import clean_trip
from script.database import database
from script.database.dtumobilitysurvey.load import load_dtumobilitysurvey
from script.analysis.energy_analysis import write_bike_trip_detail, bike_motion_energy
from script.matching.results import load_matching_results
import matplotlib.pyplot as plt


# Specify database & matching results
load_dtumobilitysurvey()
load_matching_results('result/matching/all_bike_trips_result.gpkg', id_lookup=database.create_id_lookup())

# ID of sample trip
# trip_id = 'b56fb8cb-5bd6-499c-975d-5d939e70b080'
trip_id = 'd8952247-35ca-4a08-be2d-d6d06178553d'

# Write outputs for GIS
write_bike_trip_detail(trip_id)

# Original and processed trip
raw = clean_trip(trip_id)
processed = bike_motion_energy(trip_id)

# Add speed/time differential to raw dataset
raw.set_index('t',inplace=True)
raw['raw_v'] = raw['speed']
raw['raw_dx_dt'] = raw['v']
raw['cleaned_dx_dt'] = raw['ds_clean'] / raw['dt_clean']
raw['raw_dv_dt'] = raw['speed'].diff() / raw['dt_clean']
raw['raw_dx_dt2'] = raw['v'].diff() / raw['dt']
raw['cleaned_dx_dt2'] = raw['cleaned_dx_dt'].diff() / raw['dt_clean']

processed = processed.join(raw[['raw_v','raw_dx_dt','cleaned_dx_dt',
                                'raw_dv_dt','raw_dx_dt2','cleaned_dx_dt2']])

# Plot data
plot_data = processed

# Create plot
variables = ['raw_v','raw_dx_dt','cleaned_dx_dt','speed',
             'raw_dv_dt','raw_dx_dt2','cleaned_dx_dt2','acceleration']

# Descriptive labels for each variable
variable_labels = {
    'raw_v': 'speed – raw waypoint data (m/s)',
    'raw_dx_dt': 'speed – raw position differential (m/s)',
    'cleaned_dx_dt': 'speed – cleaned position differential (m/s)',
    'speed': 'speed – modelled (m/s)',
    'raw_dv_dt': 'acceleration – waypoint speed differential (m/s²)',
    'raw_dx_dt2': 'acceleration – raw position double-differential (m/s²)',
    'cleaned_dx_dt2': 'acceleration – cleaned position double-differential (m/s²)',
    'acceleration': 'acceleration – modelled (m/s²)'
}

fig, axes = plt.subplots(len(variables), 1, figsize=(5, 8), sharex=True)

for ax, var in zip(axes, variables):
    data_to_plot = plot_data[[var, 'date']].dropna()
    color = 'C3' if var in ['speed', 'acceleration'] else 'C0'
    ax.plot(data_to_plot['date'], data_to_plot[var], color=color)
    ax.set_title(variable_labels[var])
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel('time')

# Set x-axis limits for all subplots
import pandas as pd
xlim_start = pd.Timestamp(plot_data['date'].iloc[0].date()) + pd.Timedelta(hours=18, minutes=2, seconds=25)
xlim_end = pd.Timestamp(plot_data['date'].iloc[0].date()) + pd.Timedelta(hours=18, minutes=4, seconds=35)
for ax in axes:
    ax.set_xlim(xlim_start, xlim_end)

# Set major ticks at 30s intervals (at :00 and :30) and minor ticks at 15s intervals
axes[-1].xaxis.set_major_locator(plt.matplotlib.dates.SecondLocator(bysecond=[0, 30]))
axes[-1].xaxis.set_minor_locator(plt.matplotlib.dates.SecondLocator(bysecond=[15, 45]))
axes[-1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%H:%M:%S'))

plt.tight_layout()
plt.savefig('result/papers/agile/trajectory_sample.png', dpi=300, bbox_inches='tight')
plt.show()

####### MAP-MATCHING COMPARISON #######
trip_id = 'f60e4f22-ca86-407c-bb46-8ea0faa4557f'
write_bike_trip_detail(trip_id)