import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:onnxruntime/onnxruntime.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../../core/config/app_config.dart';
import '../../core/utils/vector_math.dart';
import 'onnx_inference_engine.dart';
import 'turkish_wordpiece_tokenizer.dart';

/// Gercek Android/Flutter ONNX Runtime FFI motoru.
/// - `OrtSession.fromFile` ile dusuk RAM ayak izi.
/// - `runAsync` ile yerlesik arka plan Isolate cikarimi (UI thread bloklanmaz).
/// - Arama aninda yalnizca `encodeTurkishText` calisir; ML Kit kullanilmaz.
class OnnxInferenceEngineImpl implements OnnxInferenceEngine {
  OrtSession? _visionSession;
  OrtSession? _textSession;
  String? _visionModelPath;
  String? _textModelPath;
  bool _initialized = false;

  @override
  Future<void> initialize() async {
    if (_initialized) return;
    OrtEnv.instance.init();

    final supportDir = await getApplicationSupportDirectory();
    final modelsDir = Directory(p.join(supportDir.path, 'models'));
    if (!await modelsDir.exists()) {
      await modelsDir.create(recursive: true);
    }

    _visionModelPath = await _ensureAssetExtracted(
      AppConfig.visionModelAsset,
      p.join(modelsDir.path, p.basename(AppConfig.visionModelAsset)),
    );
    _textModelPath = await _ensureAssetExtracted(
      AppConfig.textModelAsset,
      p.join(modelsDir.path, p.basename(AppConfig.textModelAsset)),
    );

    // Metin kodlayiciyi arama icin hazir tut; gorsel oturumu gerekince acilir
    _textSession = _createSession(_textModelPath!);
    _initialized = true;
  }

  OrtSession _createSession(String modelPath) {
    final options = OrtSessionOptions()
      ..setIntraOpNumThreads(4)
      ..setInterOpNumThreads(1)
      ..setSessionGraphOptimizationLevel(GraphOptimizationLevel.ortEnableAll);
    try {
      return OrtSession.fromFile(File(modelPath), options);
    } finally {
      options.release();
    }
  }

  Future<String> _ensureAssetExtracted(
    String assetKey,
    String targetPath,
  ) async {
    final outFile = File(targetPath);
    if (await outFile.exists() && await outFile.length() > 1024) {
      return targetPath;
    }
    final byteData = await rootBundle.load(assetKey);
    final bytes = byteData.buffer.asUint8List(
      byteData.offsetInBytes,
      byteData.lengthInBytes,
    );
    await outFile.writeAsBytes(bytes, flush: true);
    return targetPath;
  }

  /// Arka plan on-indeksleme baslarken gorsel oturumu acar.
  void ensureVisionSession() {
    if (_visionSession != null) return;
    if (!_initialized || _visionModelPath == null) {
      throw StateError('OnnxInferenceEngineImpl.initialize() once cagrilmali.');
    }
    _visionSession = _createSession(_visionModelPath!);
  }

  /// Indeksleme bittiginde gorsel model RAM'ini serbest birakmak icin kullanilabilir.
  void releaseVisionSession() {
    _visionSession?.release();
    _visionSession = null;
  }

  @override
  Future<Float32List> encodeImageTensor(Float32List chwRgbTensor) async {
    await initialize();
    ensureVisionSession();

    const size = AppConfig.imageInputSize;
    final inputTensor = OrtValueTensor.createTensorWithDataList(
      chwRgbTensor,
      [1, 3, size, size],
    );
    final runOptions = OrtRunOptions();
    List<OrtValue?>? outputs;

    try {
      outputs = await _visionSession!.runAsync(
        runOptions,
        {'pixel_values': inputTensor},
      );
      final raw = _extractFirstVector(outputs);
      return VectorMath.l2Normalize(raw);
    } finally {
      inputTensor.release();
      runOptions.release();
      if (outputs != null) {
        for (final out in outputs) {
          out?.release();
        }
      }
    }
  }

  @override
  Future<Float32List> encodeTurkishText(TokenizedInput input) async {
    await initialize();

    final seqLen = input.inputIds.length;
    final idsTensor = OrtValueTensor.createTensorWithDataList(
      input.inputIds,
      [1, seqLen],
    );
    final maskTensor = OrtValueTensor.createTensorWithDataList(
      input.attentionMask,
      [1, seqLen],
    );
    final runOptions = OrtRunOptions();
    List<OrtValue?>? outputs;

    try {
      outputs = await _textSession!.runAsync(
        runOptions,
        {
          'input_ids': idsTensor,
          'attention_mask': maskTensor,
        },
      );
      final raw = _extractFirstVector(outputs);
      return VectorMath.l2Normalize(raw);
    } finally {
      idsTensor.release();
      maskTensor.release();
      runOptions.release();
      if (outputs != null) {
        for (final out in outputs) {
          out?.release();
        }
      }
    }
  }

  Float32List _extractFirstVector(List<OrtValue?>? outputs) {
    if (outputs == null || outputs.isEmpty || outputs.first == null) {
      throw StateError('ONNX oturumu bos cikti dondurdu.');
    }
    final dynamic val = outputs.first!.value;
    if (val is List && val.isNotEmpty && val.first is List) {
      final row = (val.first as List).cast<num>();
      return Float32List.fromList(row.map((e) => e.toDouble()).toList());
    }
    if (val is List) {
      final row = val.cast<num>();
      return Float32List.fromList(row.map((e) => e.toDouble()).toList());
    }
    throw StateError('Beklenmeyen ONNX cikti sekli: ${val.runtimeType}');
  }

  @override
  Future<void> dispose() async {
    _visionSession?.release();
    _visionSession = null;
    _textSession?.release();
    _textSession = null;
    if (_initialized) {
      OrtEnv.instance.release();
      _initialized = false;
    }
  }
}
