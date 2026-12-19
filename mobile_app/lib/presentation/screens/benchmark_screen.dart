import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/config/app_config.dart';
import '../providers/gallery_search_providers.dart';

class BenchmarkScreen extends ConsumerWidget {
  const BenchmarkScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final state = ref.watch(gallerySearchProvider);
    final notifier = ref.read(gallerySearchProvider.notifier);
    final stats = state.storageStats;
    final dbMb = ((stats?.dbSizeBytes ?? 0) / (1024 * 1024)).toStringAsFixed(2);

    final runs = state.benchmarkRuns;
    final avgTotal = runs.isEmpty
        ? 0.0
        : runs.map((e) => e.totalMs).reduce((a, b) => a + b) / runs.length;
    final avgOnnx = runs.isEmpty
        ? 0.0
        : runs.map((e) => e.textInferenceMs).reduce((a, b) => a + b) /
            runs.length;

    return Scaffold(
      appBar: AppBar(
        title: const Text('İndeks & Cihaz Benchmark'),
        actions: [
          if (runs.isNotEmpty)
            IconButton(
              tooltip: 'JSON Kopyala',
              onPressed: () async {
                await Clipboard.setData(
                  ClipboardData(text: notifier.exportBenchmarkJson()),
                );
                if (context.mounted) {
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(
                      content: Text('Benchmark JSON panoya kopyalandı.'),
                    ),
                  );
                }
              },
              icon: const Icon(Icons.copy),
            ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Yerel Hibrit İndeks Özeti',
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                  ),
                  const SizedBox(height: 10),
                  _StatRow('İndekslenmiş Fotoğraf', '${state.indexedCount}'),
                  _StatRow('SQLite + FTS5 Boyutu', '$dbMb MB'),
                  _StatRow('Model Sürümü', AppConfig.modelVersion),
                  _StatRow('ONNX Model Paketi', '92.99 MB (36.0 + 57.0 MB)'),
                  _StatRow('Arama Anında ML Kit', 'Hayır (0 çağrı)'),
                  if (state.lastIndexingTelemetry != null)
                    _StatRow(
                      'Son İndeksleme Hızı',
                      '${state.lastIndexingTelemetry!.photosPerSecond.toStringAsFixed(2)} foto/sn '
                      '(${state.lastIndexingTelemetry!.newlyIndexed} yeni)',
                    ),
                ],
              ),
            ),
          ),
          if (stats != null && stats.albumCounts.isNotEmpty) ...[
            const SizedBox(height: 12),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Albüm Dağılımı',
                      style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 8),
                    for (final entry in stats.albumCounts.entries.take(8))
                      _StatRow(entry.key, '${entry.value}'),
                  ],
                ),
              ),
            ),
          ],
          const SizedBox(height: 12),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Canlı 5-Sorgu Gecikme Testi',
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                  ),
                  const SizedBox(height: 6),
                  const Text(
                    '5 standart Türkçe istemle cihaz içi ONNX Metin Kodlayıcı + FTS5 + Kosinüs sıralama süresini ölçer.',
                    style: TextStyle(fontSize: 13),
                  ),
                  const SizedBox(height: 12),
                  SizedBox(
                    width: double.infinity,
                    child: FilledButton.icon(
                      onPressed: state.isBenchmarking
                          ? null
                          : () => notifier.runDeviceBenchmark(),
                      icon: state.isBenchmarking
                          ? const SizedBox(
                              width: 16,
                              height: 16,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            )
                          : const Icon(Icons.play_arrow),
                      label: Text(
                        state.isBenchmarking
                            ? 'Ölçüm Yapılıyor...'
                            : 'Benchmark Başlat',
                      ),
                    ),
                  ),
                  if (runs.isNotEmpty) ...[
                    const Divider(height: 20),
                    _StatRow(
                      'Ortalama Toplam Arama',
                      '${avgTotal.toStringAsFixed(2)} ms',
                    ),
                    _StatRow(
                      'Ortalama ONNX Text',
                      '${avgOnnx.toStringAsFixed(2)} ms',
                    ),
                    const SizedBox(height: 8),
                    for (final r in runs)
                      Padding(
                        padding: const EdgeInsets.symmetric(vertical: 4),
                        child: Row(
                          children: [
                            Expanded(
                              child: Text(
                                r.prompt,
                                style: const TextStyle(fontSize: 12),
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                            Text(
                              '${r.totalMs.toStringAsFixed(1)} ms '
                              '(ONNX ${r.textInferenceMs.toStringAsFixed(1)})',
                              style: const TextStyle(
                                fontSize: 12,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ],
                        ),
                      ),
                  ],
                ],
              ),
            ),
          ),
          const SizedBox(height: 16),
          OutlinedButton.icon(
            onPressed: state.indexingProgress.isRunning
                ? null
                : () async {
                    final ok = await showDialog<bool>(
                      context: context,
                      builder: (ctx) => AlertDialog(
                        title: const Text('İndeksi Sıfırla?'),
                        content: const Text(
                          'Tüm önceden çıkarılmış vektörler ve FTS5 kayıtları silinecek (fotoğraflarınız silinmez).',
                        ),
                        actions: [
                          TextButton(
                            onPressed: () => Navigator.of(ctx).pop(false),
                            child: const Text('Vazgeç'),
                          ),
                          FilledButton(
                            onPressed: () => Navigator.of(ctx).pop(true),
                            child: const Text('Sıfırla'),
                          ),
                        ],
                      ),
                    );
                    if (ok == true) {
                      await notifier.clearIndex();
                    }
                  },
            icon: const Icon(Icons.delete_outline),
            label: const Text('Yerel İndeksi Temizle'),
          ),
        ],
      ),
    );
  }
}

class _StatRow extends StatelessWidget {
  const _StatRow(this.label, this.value);

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 3),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: const TextStyle(fontSize: 13)),
          Text(
            value,
            style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
          ),
        ],
      ),
    );
  }
}
