/// Uygulama geneli model ve hibrit arama sabitleri.
class AppConfig {
  const AppConfig._();

  static const String modelVersion = 'mclip2_s0_tr_small_v1';
  static const int embedDim = 512;
  static const int imageInputSize = 256;
  static const int maxTextTokens = 64;

  static const String visionModelAsset =
      'assets/models/mobileclip2_s0_visual_int8.onnx';
  static const String textModelAsset =
      'assets/models/turkish_text_encoder_fp16.onnx';
  static const String vocabAsset = 'assets/models/vocab.txt';

  /// Hibrit skorlama agirliklari (alpha + beta + gamma = 1.0)
  static const double semanticWeight = 0.80;
  static const double ftsWeight = 0.12;
  static const double exifWeight = 0.08;

  /// Bellek dostu artimli indeksleme parti boyutu
  static const int indexBatchSize = 12;
}
