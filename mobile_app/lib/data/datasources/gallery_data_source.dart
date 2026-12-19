import 'dart:typed_data';

import 'package:photo_manager/photo_manager.dart';

import '../../core/utils/turkish_text_utils.dart';

class GalleryPhotoRecord {
  const GalleryPhotoRecord({
    required this.entity,
    required this.assetId,
    required this.albumName,
    required this.takenAtMs,
    required this.modifiedAtMs,
    required this.width,
    required this.height,
  });

  final AssetEntity entity;
  final String assetId;
  final String albumName;
  final int takenAtMs;
  final int modifiedAtMs;
  final int width;
  final int height;
}

/// Android MediaStore / photo_manager uzerinden galeri tarama ve Turkce FTS5 metadata uretici.
class GalleryDataSource {
  static const List<String> _monthsTr = [
    'ocak',
    'şubat',
    'mart',
    'nisan',
    'mayıs',
    'haziran',
    'temmuz',
    'ağustos',
    'eylül',
    'ekim',
    'kasım',
    'aralık',
  ];

  Future<bool> requestGalleryPermission() async {
    final perm = await PhotoManager.requestPermissionExtend();
    return perm.isAuth || perm.hasAccess;
  }

  Future<List<GalleryPhotoRecord>> fetchAllGalleryPhotos() async {
    final albums = await PhotoManager.getAssetPathList(
      type: RequestType.image,
      hasAll: true,
    );

    final byId = <String, GalleryPhotoRecord>{};

    // Once spesifik albumleri tara ki "Recent/Tumu" yerine gercek album adi kaydedilsin
    final orderedAlbums = [...albums]
      ..sort((a, b) => (a.isAll ? 1 : 0).compareTo(b.isAll ? 1 : 0));

    for (final album in orderedAlbums) {
      final total = await album.assetCountAsync;
      if (total == 0) continue;

      const pageSize = 200;
      for (int page = 0; page * pageSize < total; page++) {
        final assets = await album.getAssetListPaged(
          page: page,
          size: pageSize,
        );
        for (final asset in assets) {
          if (byId.containsKey(asset.id)) continue;
          byId[asset.id] = GalleryPhotoRecord(
            entity: asset,
            assetId: asset.id,
            albumName: album.name,
            takenAtMs: asset.createDateTime.millisecondsSinceEpoch,
            modifiedAtMs: asset.modifiedDateTime.millisecondsSinceEpoch,
            width: asset.width,
            height: asset.height,
          );
        }
      }
    }

    return byId.values.toList();
  }

  /// Hizli Vision on-isleme icin 512x512 kucuk resim baytlarini ceker (48MP decode etmez).
  Future<Uint8List?> readThumbnailBytes(AssetEntity entity) {
    return entity.thumbnailDataWithSize(
      const ThumbnailSize(512, 512),
      quality: 92,
    );
  }

  Future<String> resolveFilePath(AssetEntity entity) async {
    final file = await entity.file;
    return file?.path ?? entity.relativePath ?? entity.id;
  }

  Future<LatLng?> readLatLng(AssetEntity entity) async {
    try {
      final latLng = await entity.latlngAsync();
      if (latLng == null || (latLng.latitude == 0 && latLng.longitude == 0)) {
        return null;
      }
      return latLng;
    } catch (_) {
      return null;
    }
  }

  /// SQLite FTS5 icin Turkce aranabilir metadata metni olusturur (album, yil, ay, mevsim).
  static String buildSearchableMetadata({
    required String albumName,
    required int takenAtMs,
    String? locationLabel,
  }) {
    final dt = DateTime.fromMillisecondsSinceEpoch(takenAtMs);
    final monthName = _monthsTr[(dt.month - 1).clamp(0, 11)];
    final season = switch (dt.month) {
      12 || 1 || 2 => 'kış',
      3 || 4 || 5 => 'ilkbahar bahar',
      6 || 7 || 8 => 'yaz',
      _ => 'sonbahar güz',
    };

    final albumLower = TurkishTextUtils.toLowerCaseTr(albumName);
    final extraAlbumTr = albumLower.contains('screenshot')
        ? 'ekran görüntüsü screenshot'
        : albumLower.contains('camera') || albumLower.contains('dcim')
            ? 'kamera fotoğraf'
            : '';

    final parts = <String>[
      albumLower,
      extraAlbumTr,
      dt.year.toString(),
      monthName,
      season,
      if (locationLabel != null && locationLabel.isNotEmpty)
        TurkishTextUtils.toLowerCaseTr(locationLabel),
    ];
    return TurkishTextUtils.normalizeWhitespace(parts.join(' '));
  }
}
