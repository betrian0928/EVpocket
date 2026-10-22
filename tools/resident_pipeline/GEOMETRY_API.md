# Resident geometry integration

`ResidentGeometry.cpp.inc` is included inside `DagrEngine`'s public section, before the feature subsystem. It uses existing engine Vulkan allocation, descriptor and recording helpers. The caller must hold the engine mutex and complete the prior fence before changing descriptors or freeing buffers.

1. Prepare the existing block1 graph's integer inputs, queue, positions, edge/count buffers. No block1 feature convolution belongs in pass A.
2. Call `prepareResidentGeometry(assets, n, poolInts24, poolFloats28, inputPositions, inputEdges, edgeStride, maxNeighbors)` before command recording. Inputs are borrowed Vulkan buffers; configurations preserve the existing float bit patterns.
3. Begin pass A and record the original block1 graph shader. Its compute-write barrier must precede geometry consumption.
4. Call `recordResidentGeometry()`. It only records the four pools. It neither submits nor waits and adds no timestamp calls.
5. End/submit/wait once, then call `readResidentGeometry()`. Enter feature preparation only if this returns successfully and `residentGeometryReady_` is true.
6. Call `destroyResidentGeometry()` after the last fence and before destroying the Vulkan device. Geometry buffers and descriptor sets are independent of `selectSlot` and are never swapped into old layer slots.

`residentGeometry_[0..3]` corresponds to pool1..pool4. Each level retains GPU `members`, `bases`, `counts`, `positions`, `edges`, and `meta`, with the associated capacity fields. The node and edge shaders use the upstream metadata for actual active lengths; fixed-capacity dispatch is not permission to consume inactive tails.

After readback, `nodes`, `edgeCount`, `inputNodes`, `hostPositions`, `hostEdges`, and `hostCounts` are valid. `hostEdges` is compact `[2, edgeCount]`; GPU `edges` is `[2, maxEdges]`. GPU `meta` is `[clusterCount, memberTotal, edgeCount, error]`. Members/bases/counts stay resident for feature reduction; they are not copied to CPU by the production path.

Pool1 consumes block1's fixed-stride incoming graph. Pool2..pool4 directly consume the preceding pool's sorted COO, so no intermediate CPU or GPU incoming conversion is required inside A. Bitmaps and scans preserve lexicographic source/destination ordering. The integer scan preserves ascending raw voxel identity; position reduction preserves the original FP32 division/refinement, Kahan sequence, and pixel snapping. Batch is fixed at zero, matching the current single-stream native-owned network.

Capacities are proven before A: clusters cannot exceed either input nodes or voxel capacity; deduplicated edges cannot exceed input edges or `C * (C - 1)`. Root capacity is retained across smaller windows. Allocation/range failures reject the call before B; this first version does not silently truncate graph members or neighbors.

Error paths leave `residentGeometryReady_` false and public N/E counts zero. Each downstream stage reads only bounded metadata and buffers, even if an earlier stage failed. The host validates member totals, finite positions, nonempty clusters, and canonical non-self edges before publishing the plan.

Local validation completed: all three GLSL shaders compile with the bundled NDK `glslc -O`; the include compiles in the exact v4 engine with Android clang++ `-std=c++20 -O3 -Wall -Wextra -Werror -fsyntax-only`. This is compile validation only. Independent GPU executions may choose different atomic member scatter orders, as the previous implementation already could; device tests must examine geometry/next-voxel changes and full heads, and must not silently widen error tolerances.
