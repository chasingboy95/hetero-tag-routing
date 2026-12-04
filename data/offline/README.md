# Offline HGB DBLP
Archive mirrored from https://github.com/Gcjh/HVP-HGCL/blob/a754a48260b544c14c51d39691dc46aae9c586f5/data/DBLP.zip . Upstream project identifies its data as HGB. Git blob SHA 1016ed1ad5df004ba4abb4aaa8044308f41d65c7; byte count 2567741. Source ZIP directory verified to contain the five PyG-required raw files. Original Google Drive archive not available for bytewise comparison; do not claim verified equivalence. See upstream HGB https://github.com/THUDM/HGB and source repository for attribution and conditions. Official test labels remain untrusted. The loader checks ZIP integrity and raw-file conflicts before using the local data.

ZIP entries: 
- DBLP/ (0 bytes, CRC32 00000000)
- __MACOSX/._DBLP (312 bytes, CRC32 1de30f14)
- DBLP/link.dat (4397126 bytes, CRC32 ecb16e15)
- __MACOSX/DBLP/._link.dat (212 bytes, CRC32 812fd711)
- DBLP/.DS_Store (6148 bytes, CRC32 6d88006a)
- __MACOSX/DBLP/._.DS_Store (120 bytes, CRC32 38c0880b)
- DBLP/info.dat (1035 bytes, CRC32 2218167e)
- __MACOSX/DBLP/._info.dat (212 bytes, CRC32 812fd711)
- DBLP/meta.dat (506 bytes, CRC32 4d5f0c95)
- __MACOSX/DBLP/._meta.dat (212 bytes, CRC32 812fd711)
- DBLP/label.dat (28780 bytes, CRC32 e79b8b68)
- DBLP/label.dat.test (67369 bytes, CRC32 b17be0ea)
- DBLP/node.dat (127509920 bytes, CRC32 ae0d23c8)

## IMDB and ACM offline archives
Source: https://github.com/CrawlScript/gnn_datasets/tree/master/HGB . IMDB.zip Git blob SHA 324daa693ed2acaa5731303e8b53ff5e43a0637c (2308004 bytes); ACM.zip Git blob SHA a949ccaa41f0f147c72ec1fa444ab5ccae128217 (4135915 bytes). ACM is stored in six ordered binary parts because of connector upload limits. Installer reconstructs original bytes in memory and checks original Git blob SHA, ZIP CRCs, required raw files and conflicts. Official Google Drive byte equivalence has not been independently established. Source archive contents and PyG loading remain to be validated on the experiment host. No Google Drive fallback is intended for these three datasets.
