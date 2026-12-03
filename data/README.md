
## Data
Download from Google Drive: [Baby/Sports/Clothing etc.](https://drive.google.com/drive/folders/13cBy1EA_saTUuXxVllKgtfci2A09jyaG?usp=sharing)
The data already contains text and image features extracted from Sentence-Transformers and CNN.

* Please move your downloaded data into this dir for model training.

Use directories baby/, sports/, clothing/ and elec/. Each contains <alias>.inter (tab-separated userID, itemID and x_label), image_feat.npy and text_feat.npy. x_label values 0, 1 and 2 denote the fixed training, validation and test partitions. IDs must be zero-based and feature row i must refer to catalog item i. Use the paper's 8:1:1 partitions when reproducing its protocol.
