import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../domain/entities/indexed_photo.dart';
import '../providers/gallery_search_providers.dart';
import 'benchmark_screen.dart';
import 'photo_detail_screen.dart';

class SearchScreen extends ConsumerStatefulWidget {
  const SearchScreen({super.key, this.autoLoadStats = true});

  final bool autoLoadStats;

  @override
  ConsumerState<SearchScreen> createState() => _SearchScreenState();
}

class _SearchScreenState extends ConsumerState<SearchScreen> {
  final TextEditingController _controller = TextEditingController();

  static const List<String> _examplePrompts = [
    'sahilde koşan köpek',
    'gün batımı',
    '2025',
    'ekran görüntüsü',
    'kahve ve masa',
    'karlı dağ',
    'kedi',
  ];

  @override
  void initState() {
    super.initState();
    if (widget.autoLoadStats) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        ref.read(gallerySearchProvider.notifier).loadInitialStats();
      });
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _runQuery(String query) {
    _controller.text = query;
    _controller.selection = TextSelection.fromPosition(
      TextPosition(offset: query.length),
    );
    FocusScope.of(context).unfocus();
    ref.read(gallerySearchProvider.notifier).search(query);
  }

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(gallerySearchProvider);
    final notifier = ref.read(gallerySearchProvider.notifier);
    final scheme = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(
        title: const Text(
          'Türkçe Galeri Arama',
          style: TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
        ),
        actions: [
          Tooltip(
            message: '%100 Çevrimdışı (ML Kit Yok)',
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
              decoration: BoxDecoration(
                color: scheme.primaryContainer,
                borderRadius: BorderRadius.circular(12),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(Icons.offline_bolt, size: 14, color: scheme.primary),
                  const SizedBox(width: 3),
                  Text(
                    'Çevrimdışı',
                    style: TextStyle(
                      fontSize: 11,
                      fontWeight: FontWeight.w600,
                      color: scheme.onPrimaryContainer,
                    ),
                  ),
                ],
              ),
            ),
          ),
          IconButton(
            tooltip: 'Galeriyi İndeksle',
            onPressed: state.indexingProgress.isRunning
                ? null
                : () => notifier.startIncrementalIndexing(),
            icon: const Icon(Icons.sync),
          ),
          IconButton(
            tooltip: 'İndeks & Benchmark',
            onPressed: () {
              Navigator.of(context).push(
                MaterialPageRoute<void>(
                  builder: (_) => const BenchmarkScreen(),
                ),
              );
            },
            icon: const Icon(Icons.speed),
          ),
        ],
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
            child: TextField(
              controller: _controller,
              textInputAction: TextInputAction.search,
              onSubmitted: _runQuery,
              decoration: InputDecoration(
                hintText: 'Örn: geçen yaz sahilde koşan köpek...',
                prefixIcon: const Icon(Icons.search),
                suffixIcon: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    if (_controller.text.isNotEmpty)
                      IconButton(
                        icon: const Icon(Icons.clear),
                        onPressed: () {
                          _controller.clear();
                          notifier.search('');
                          setState(() {});
                        },
                      ),
                    IconButton(
                      tooltip: 'Ara',
                      icon: const Icon(Icons.arrow_forward),
                      onPressed: () => _runQuery(_controller.text),
                    ),
                  ],
                ),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(16),
                ),
                filled: true,
              ),
              onChanged: (_) => setState(() {}),
            ),
          ),
          SizedBox(
            height: 40,
            child: ListView.separated(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              scrollDirection: Axis.horizontal,
              itemBuilder: (_, i) {
                final chipText = _examplePrompts[i];
                return ActionChip(
                  label: Text(chipText, style: const TextStyle(fontSize: 12)),
                  onPressed: () => _runQuery(chipText),
                );
              },
              separatorBuilder: (_, __) => const SizedBox(width: 8),
              itemCount: _examplePrompts.length,
            ),
          ),
          if (state.indexingProgress.isRunning)
            _IndexingBanner(
              progress: state.indexingProgress,
              onStop: notifier.stopIndexing,
            ),
          if (state.errorMessage != null)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
              child: MaterialBanner(
                content: Text(state.errorMessage!),
                backgroundColor: scheme.errorContainer,
                actions: [
                  TextButton(
                    onPressed: () => notifier.loadInitialStats(),
                    child: const Text('Tamam'),
                  ),
                ],
              ),
            ),
          if (state.lastSearchTelemetry != null && state.results.isNotEmpty)
            _TelemetryStrip(
              resultCount: state.filteredResults.length,
              telemetry: state.lastSearchTelemetry!,
            ),
          if (state.resultAlbums.length > 1)
            SizedBox(
              height: 40,
              child: ListView(
                scrollDirection: Axis.horizontal,
                padding: const EdgeInsets.symmetric(horizontal: 16),
                children: [
                  Padding(
                    padding: const EdgeInsets.only(right: 8),
                    child: FilterChip(
                      label: const Text('Tümü'),
                      selected: state.selectedAlbum == null,
                      onSelected: (_) => notifier.selectAlbumFilter(null),
                    ),
                  ),
                  for (final album in state.resultAlbums)
                    Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: FilterChip(
                        label: Text(album),
                        selected: state.selectedAlbum == album,
                        onSelected: (_) => notifier.selectAlbumFilter(album),
                      ),
                    ),
                ],
              ),
            ),
          const SizedBox(height: 6),
          Expanded(
            child: _buildBody(context, state, notifier),
          ),
        ],
      ),
    );
  }

  Widget _buildBody(
    BuildContext context,
    GallerySearchState state,
    GallerySearchNotifier notifier,
  ) {
    if (state.isSearching) {
      return const Center(child: CircularProgressIndicator());
    }

    if (state.indexedCount == 0 && !state.indexingProgress.isRunning) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(28),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                Icons.photo_library_outlined,
                size: 64,
                color: Theme.of(context).colorScheme.primary,
              ),
              const SizedBox(height: 16),
              const Text(
                'Henüz İndekslenmiş Fotoğraf Yok',
                style: TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 8),
              const Text(
                'Fotoğraflarınız cihaz içinde önceden analiz edilip yerel hibrit indekse kaydedilir. Arama sırasında internet veya ML Kit kullanılmaz.',
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 20),
              FilledButton.icon(
                onPressed: () => notifier.startIncrementalIndexing(),
                icon: const Icon(Icons.auto_awesome),
                label: const Text('Galeriyi Şimdi İndeksle'),
              ),
            ],
          ),
        ),
      );
    }

    final items = state.filteredResults;
    if (items.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.manage_search, size: 52),
              const SizedBox(height: 12),
              Text(
                state.activeQuery.isEmpty
                    ? '${state.indexedCount} fotoğraf aramaya hazır.\nYukarıya Türkçe bir istem yazın.'
                    : '"${state.activeQuery}" için eşleşen fotoğraf bulunamadı.',
                textAlign: TextAlign.center,
              ),
            ],
          ),
        ),
      );
    }

    return GridView.builder(
      padding: const EdgeInsets.fromLTRB(12, 4, 12, 16),
      gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
        crossAxisCount: 3,
        crossAxisSpacing: 6,
        mainAxisSpacing: 6,
      ),
      itemCount: items.length,
      itemBuilder: (ctx, idx) {
        final result = items[idx];
        return _PhotoResultTile(
          result: result,
          onTap: () async {
            final similarAssetId = await Navigator.of(ctx).push<String>(
              MaterialPageRoute<String>(
                builder: (_) => PhotoDetailScreen(result: result),
              ),
            );
            if (similarAssetId != null && mounted) {
              _controller.clear();
              notifier.findSimilar(similarAssetId);
            }
          },
        );
      },
    );
  }
}

class _IndexingBanner extends StatelessWidget {
  const _IndexingBanner({
    required this.progress,
    required this.onStop,
  });

  final IndexingProgress progress;
  final VoidCallback onStop;

  @override
  Widget build(BuildContext context) {
    final pct = (progress.ratio * 100).toStringAsFixed(0);
    return Card(
      margin: const EdgeInsets.fromLTRB(16, 8, 16, 4),
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const SizedBox(
                  width: 16,
                  height: 16,
                  child: CircularProgressIndicator(strokeWidth: 2),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(
                    'Ön-İndeksleme: ${progress.processed} / ${progress.total} (%$pct)'
                    '${progress.currentAlbum != null ? ' • ${progress.currentAlbum}' : ''}',
                    style: const TextStyle(fontWeight: FontWeight.w500),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                TextButton(
                  onPressed: onStop,
                  child: const Text('Durdur'),
                ),
              ],
            ),
            const SizedBox(height: 6),
            LinearProgressIndicator(
              value: progress.total > 0 ? progress.ratio : null,
            ),
          ],
        ),
      ),
    );
  }
}

class _TelemetryStrip extends StatelessWidget {
  const _TelemetryStrip({
    required this.resultCount,
    required this.telemetry,
  });

  final int resultCount;
  final dynamic telemetry;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 6, 16, 2),
      child: Row(
        children: [
          Icon(
            Icons.bolt,
            size: 16,
            color: Theme.of(context).colorScheme.primary,
          ),
          const SizedBox(width: 4),
          Expanded(
            child: Text(
              '$resultCount sonuç • ${telemetry.totalMs.toStringAsFixed(1)} ms '
              '(ONNX: ${telemetry.textInferenceMs.toStringAsFixed(1)} ms, '
              'Vektör: ${telemetry.rankMs.toStringAsFixed(1)} ms)',
              style: Theme.of(context).textTheme.bodySmall,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }
}

class _PhotoResultTile extends StatelessWidget {
  const _PhotoResultTile({
    required this.result,
    required this.onTap,
  });

  final SearchResult result;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final pct = (result.hybridScore * 100).clamp(0, 100).toStringAsFixed(0);
    final file = File(result.photo.filePath);

    return GestureDetector(
      onTap: onTap,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(10),
        child: Stack(
          fit: StackFit.expand,
          children: [
            Image.file(
              file,
              fit: BoxFit.cover,
              cacheWidth: 360,
              errorBuilder: (_, __, ___) => Container(
                color: Theme.of(context).colorScheme.surfaceContainerHighest,
                child: const Icon(Icons.broken_image_outlined),
              ),
            ),
            Positioned(
              right: 6,
              bottom: 6,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.68),
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Text(
                  '%$pct',
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 11,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
