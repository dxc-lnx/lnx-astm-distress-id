// Patch clean: a patch is repaired pavement, so no other distress lies inside it. Polygons overlapping a
// patch are trimmed; between patches the higher severity wins (Patch-H > Patch-M > Patch-L).
#pragma once

#include "core/label_io.h"

#include <QSet>
#include <QString>

namespace dr {

bool is_patch(int cls);
int patch_rank(int cls);  // Patch-H 3, Patch-M 2, Patch-L 1, else 0

struct PatchCleanResult {
  int trimmed = 0;  // polygons cut back (possibly split into several)
  int removed = 0;  // polygons that were entirely inside patches
  bool changed() const { return trimmed || removed; }
};

// Trim every polygon by the patches that outrank it: non-patch polygons by all patches, a patch by the
// higher-severity patches. sx, sy = image px per normalized unit (rasterized on the image pixel grid).
// Trimmed polygons are re-traced and may split (same cls/origin/source, new uid, user = `user`); a hole
// becomes a keyhole. Untouched polygons are kept exactly (same points and uid).
PatchCleanResult patch_clean(Polygons& polys, double sx, double sy, const QString& user);

// Surface clean: higher surface severity is cut out of lower. Rank Weather-No 1 < Weather-M 2 < Weather-H 3
// < Ravel-M 4 < Ravel-H 5 (0 = other classes, neither cut nor cutting). Same rules as patch_clean.
int surface_rank(int cls);
PatchCleanResult surface_clean(Polygons& polys, double sx, double sy, const QString& user);

// Alligator clean: trim Alligator-M where Alligator-H covers it, and Block-H/M/L where any Alligator
// (H, M or L) covers it. Same trimming, splitting and keyhole rules as patch_clean; other classes untouched.
PatchCleanResult alligator_clean(Polygons& polys, double sx, double sy, const QString& user);

// Pothole clean: a pothole does not overlap alligator or block cracking, so every Pothole is cut out of
// Alligator-H/M/L and Block-H/M/L. Same trimming, splitting and keyhole rules as patch_clean; potholes and
// other classes untouched.
PatchCleanResult pothole_clean(Polygons& polys, double sx, double sy, const QString& user);

// Polygon Delete tool: remove the part of every polygon inside `region` (normalized points), except
// weathering (Weather-H/M/No, never trimmed), classes in `skip` and polygons whose uid is in `skip_uids`
// (hidden on the canvas). Same trimming, splitting and keyhole rules as patch_clean.
PatchCleanResult polygon_delete(Polygons& polys, const Points& region, double sx, double sy, const QString& user,
                                const QSet<int>& skip = {}, const QSet<qint64>& skip_uids = {});

// Merge tool: among the polygons whose uid is in `uids`, every group with the same cls that overlaps (directly
// or through a chain: A-B and B-C make one group) becomes a single polygon, the union of the group. Polygons
// that only share an edge do not overlap. The merged polygon is a copy (new uid) of the group's first member
// that has an AI origin, else of its first member, and takes that member's place; holes become keyholes.
// Every other polygon is kept exactly (same points and uid).
struct MergeResult {
  int merged = 0;         // polygons absorbed into merged ones
  int groups = 0;         // merged polygons produced
  QSet<qint64> new_uids;  // uids of the merged polygons
  bool changed() const { return groups > 0; }
};
MergeResult merge_overlapping(Polygons& polys, const QSet<qint64>& uids, double sx, double sy);

}  // namespace dr
