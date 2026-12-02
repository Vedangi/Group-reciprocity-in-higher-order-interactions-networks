# Data and preprocessing

The folder includes the processed files used by the experiments. This page records their sources and shows how to reconstruct the datasets. 

## Sources and repository files

| Key | Source | File used by the code | Construction |
|---|---|---|---|
| `emaileu` | [SNAP Email-Eu-core temporal network](https://snap.stanford.edu/data/email-Eu-core-temporal.html) | `data/emailEu/email-Eu-core-temporal.txt` | Download `email-Eu-core-temporal.txt.gz` and decompress it. `src/datasets.py` groups pairwise rows with a common sender and timestamp. |
| `enron` | [KONECT Enron email network](http://konect.cc/networks/enron/) | `data/enron/out.enron` | Extract `out.enron` from the KONECT archive. `src/datasets.py` performs the same timestamp grouping. |
| `dnc` | [KONECT DNC email temporal network](http://konect.cc/networks/dnc-temporalGraph/) | `data/dnc/email-dnc.edges` | Extract the edge file. It is a sender, recipient, timestamp list and is grouped by `src/datasets.py`. |
| `radoslaw` | [KONECT manufacturing email network](http://konect.cc/networks/radoslaw_email/) | `data/radoslaw/out.radoslaw_email_email` | Extract the temporal edge file. `src/datasets.py` performs the timestamp grouping. |
| `fauci` | [fauci-email](https://github.com/nveldt/fauci-email) | `data/fauci/fauci_temporal_hyperedges.csv` | Run `preprocess_fauci.py`; To and CC recipients are included. |
| `twitter` | [Congressional Tweets, Zenodo record 8215566](https://zenodo.org/records/8215566) | `data/twitter/twitter_observed_min1_events.parquet` | Run `preprocess_twitter.py` on `Congress_Tweets_20220630.xlsx`. |
| `congress` | [Fowler legislative cosponsorship data](https://doi.org/10.7910/DVN/JMZS8E) | `data/congress/congress_events.parquet` | Download and extract `Cosponsor.zip`, then run `preprocess_congress.py` as described below. |
| `dblp` | [DBLP-CSR on Mendeley Data](https://data.mendeley.com/datasets/3p9w84t5mr/1) | `data/dblp/dblp_events.parquet` | Download `DBLP-CSR.zip`, extract `authors.sql`, and run `preprocess_dblp.py`. |
| `music` | [MusicBrainz database dumps](https://musicbrainz.org/doc/MusicBrainz_Database/Download) | `data/music/music_df_events.parquet` | Extract the seven tables listed below and run `preprocess_music.py`. |

## Fauci email

Download `fauci-email-data.json` from the source repository, then run:

```bash
python data/preprocessing/preprocess_fauci.py \
   --include-cc --input /path/to/fauci-email-data.json
```
One email is one event. The sender is the event sender, and To/CC addresses form
its recipient set. Use `--include-cc` to include CC addresses as recipients.

## Congressional Twitter mentions

Download `Congress_Tweets_20220630.xlsx` from Zenodo, then run:

```bash
python data/preprocessing/preprocess_twitter.py \
  --input /path/to/Congress_Tweets_20220630.xlsx
```
One tweet is one event. Its author is the sender, and mentioned accounts are
the recipients. Usernames are lower-cased, self-mentions and duplicate
mentions are removed, and recipients are restricted to accounts that also
occur as authors of mention tweets. The script also writes
`data/twitter/twitter_node_map.csv`.

**License.** The upstream Congressional Tweets dataset is made available
under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International license (CC BY-NC-SA
4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/). This upstream-data
license is distinct from the repository's MIT software license; preprocessing
or including derived event files here does not relicense the source dataset.


## Congressional bills

Download the Cosponsor.zip data. The archive contains
the sponsor, cosponsor, and bill-date files. Then run:

```bash
python data/preprocessing/preprocess_congress.py \
  --input-dir /path/to/fowler-congress-files
```
One bill is one event: the sponsor is the sender and the cosponsors are the
recipients. The event time is the bill date in days since 1970-01-01.  The
Dataverse record lists the replication dataset under the [CC0 1.0
license](https://creativecommons.org/publicdomain/zero/1.0/).

## DBLP collaborations

Download and extract `DBLP-CSR.zip`, then run:

```bash
python data/preprocessing/preprocess_dblp.py \
  --input /path/to/DBLP-CSR/authors.sql
```

One paper is one event. The first author (position zero) is the sender and all
remaining authors are recipients. 

## MusicBrainz collaborations

Download a MusicBrainz database dump and extract these tables into one
`mbdump/` directory:

```text
artist
artist_credit_name
recording
track
medium
release_country
release_unknown_country
```

Then run:

```bash
python data/preprocessing/preprocess_music.py \
  --mbdump-dir /path/to/mbdump
```

The script retains recording credits containing `feat.`, `featuring`, or
`ft.`. The first main artist is the leader and artists after the featuring
phrase are other collaborators. Event time is the earliest known release date.
