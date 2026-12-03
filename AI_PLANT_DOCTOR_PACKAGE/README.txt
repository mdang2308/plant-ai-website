AI PLANT DOCTOR - MODEL PACKAGE

DISEASE MODEL
- ResNet50: 40 classes
- CLIP ViT-B/16 + Linear Adapter
- Disease knowledge base: thongke.xlsx

PEST MODEL
- ResNet50: 102 classes
- CLIP ViT-B/16 + Linear Adapter
- Multilingual-E5-base
- CLIP and E5 use KB2-C3
- 799 description records
- CLIP embedding dimension: 512
- E5 embedding dimension: 768

IMPORTANT
- CLIP embedding source folder was embeddings/KB2.
- Its content and metadata were verified as KB2-C3.
- E5 embedding source folder was e5_embeddings/KB2_C3.
- CLIP and E5 metadata were checked for matching records,
  class names, descriptions and description types.

This package contains model resources and configuration.
It does not yet contain the complete backend or React frontend.