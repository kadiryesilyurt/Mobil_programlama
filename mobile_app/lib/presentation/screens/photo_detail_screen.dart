import 'dart:io';

import 'package:flutter/material.dart';

import '../../domain/entities/indexed_photo.dart';

class PhotoDetailScreen extends StatelessWidget {
  const PhotoDetailScreen({super.key, required this.result});

  final SearchResult result;

  String _formatDateTr(int epochMs) {
    final dt = DateTime.fromMillisecondsSinceEpoch(epochMs);
    final dd = dt.day.toString().padLeft(2, '0');
    final mm = dt.month.toString().padLeft(2, '0');
    final hh = dt.hour.toString().padLeft(2, '0');
    final min = dt.minute.toString().padLeft(2, '0');
    return '$dd.$mm.${dt.year} $hh:$min';
  }

  @override
  Widget build(BuildContext context) {
    final photo = result.photo;
    final scheme = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(
        title: Text(photo.albumName),
        actions: [
          FilledButton.tonalIcon(
            onPressed: () => Navigator.of(context).pop<String>(photo.assetId),
            icon: const Icon(Icons.image_search, size: 18),
            label: const Text('Benzerleri Bul'),
          ),
          const SizedBox(width: 8),
        ],
      ),
      body: Column(
        children: [
          Expanded(
            child: Container(
              color: Colors.black,
              width: double.infinity,
              child: InteractiveViewer(
                minScale: 0.8,
                maxScale: 4.0,
                child: Center(
                  child: Image.file(
                    File(photo.filePath),
                    fit: BoxFit.contain,
                    errorBuilder: (_, __, ___) => const Icon(
                      Icons.broken_image_outlined,
                      size: 64,
                      color: Colors.white54,
                    ),
                  ),
                ),
              ),
            ),
          ),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.fromLTRB(16, 14, 16, 18),
            decoration: BoxDecoration(
              color: scheme.surfaceContainerLow,
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(18),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                const Text(
                  'Hibrit Skor Dökümü (ML Kit Yok)',
                  style: TextStyle(fontWeight: FontWeight.w600, fontSize: 14),
                ),
                const SizedBox(height: 8),
                _ScoreBar(
                  label: 'Toplam Hibrit',
                  value: result.hybridScore,
                  color: scheme.primary,
                ),
                _ScoreBar(
                  label: 'Semantik (Kosinüs)',
                  value: result.semanticScore,
                  color: scheme.secondary,
                ),
                _ScoreBar(
                  label: 'FTS5 Metadata',
                  value: result.ftsScore,
                  color: scheme.tertiary,
                ),
                _ScoreBar(
                  label: 'EXIF Tarih/Albüm',
                  value: result.exifScore,
                  color: Colors.teal,
                ),
                const Divider(height: 18),
                Wrap(
                  spacing: 12,
                  runSpacing: 6,
                  children: [
                    _MetaPill(
                      icon: Icons.calendar_today,
                      text: _formatDateTr(photo.takenAtMs),
                    ),
                    _MetaPill(
                      icon: Icons.photo_size_select_actual_outlined,
                      text: '${photo.width}×${photo.height}',
                    ),
                    if (photo.latitude != null && photo.longitude != null)
                      _MetaPill(
                        icon: Icons.location_on_outlined,
                        text:
                            '${photo.latitude!.toStringAsFixed(3)}, ${photo.longitude!.toStringAsFixed(3)}',
                      ),
                    _MetaPill(
                      icon: Icons.memory,
                      text: photo.modelVersion,
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _ScoreBar extends StatelessWidget {
  const _ScoreBar({
    required this.label,
    required this.value,
    required this.color,
  });

  final String label;
  final double value;
  final Color color;

  @override
  Widget build(BuildContext context) {
    final clamped = value.clamp(0.0, 1.0);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 3),
      child: Row(
        children: [
          SizedBox(
            width: 132,
            child: Text(label, style: const TextStyle(fontSize: 12)),
          ),
          Expanded(
            child: ClipRRect(
              borderRadius: BorderRadius.circular(6),
              child: LinearProgressIndicator(
                value: clamped,
                minHeight: 7,
                color: color,
              ),
            ),
          ),
          const SizedBox(width: 8),
          SizedBox(
            width: 46,
            child: Text(
              '%${(clamped * 100).toStringAsFixed(1)}',
              textAlign: TextAlign.right,
              style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
            ),
          ),
        ],
      ),
    );
  }
}

class _MetaPill extends StatelessWidget {
  const _MetaPill({required this.icon, required this.text});

  final IconData icon;
  final String text;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(icon, size: 14),
        const SizedBox(width: 4),
        Text(text, style: const TextStyle(fontSize: 12)),
      ],
    );
  }
}
