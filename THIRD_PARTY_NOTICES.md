# Third-party components and data

## vmdpy (code)

`scripts/vmd_core.py` is a port of the VMD function of **vmdpy 0.2** by Vinícius Rezende Carvalho
(https://github.com/vrcarva/vmdpy), itself based on the MATLAB code of Dominique Zosso. vmdpy is distributed under
the MIT License (as declared in its package metadata). Please cite:

- Carvalho, V. R., Moraes, M. F. D., Braga, A. P., Mendes, E. M. A. M. (2020). Evaluating five different adaptive
  decomposition methods for EEG signal seizure detection and classification. *Biomedical Signal Processing and
  Control* 62, 102073. doi:10.1016/j.bspc.2020.102073
- Dragomiretskiy, K., Zosso, D. (2014). Variational Mode Decomposition. *IEEE Transactions on Signal Processing*
  62(3), 531–544. doi:10.1109/TSP.2013.2288675

## Data (not redistributed)

- **Sunspot number**: WDC-SILSO, Royal Observatory of Belgium, Brussels (https://www.sidc.be/SILSO/). Use under the
  provider's terms and cite as the provider requests.
- **F10.7 radio flux**: daily values measured by the Dominion Radio Astrophysical Observatory (National Research
  Council Canada), obtained through the CelesTrak space-weather file (https://celestrak.org/SpaceData/). Use under
  the providers' terms.

`scripts/get_data.py` downloads these files from the providers; this repository does not contain them.
