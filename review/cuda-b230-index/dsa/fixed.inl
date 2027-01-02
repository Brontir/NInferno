            const int per    = kMmaRows / heads;
            const int groups = (row_columns + per - 1) / per;
            dim3 grid((max_keys - 1) / (kMmaKeys * kMmaKeyTiles) + 1, rows * groups);
            // Only H4 and H8 amortize a fixed reduction across the measured range.
            auto score = heads == 4   ? score_mma_kernel<4, 4>
                         : heads == 8 ? score_mma_kernel<8, 4>
                                      : score_mma_kernel<0, 4>;
            // Spend spare CTAs on shorter key walks. Count the
            // unexpanded grid, including every query group.
            const bool spread =
                (heads == 4 || heads == 8) && max_keys > top_k && grid.x <= sms / grid.y;
            if (spread && row_columns > (heads == 4 ? 8 : 2)) {
                grid.x = (max_keys - 1) / (2 * kMmaKeys) + 1;
                score  = heads == 4 ? score_mma_kernel<4, 4, 2> : score_mma_kernel<8, 4, 2>;
            }
            // A single 16-row query panel fits. Partition the keys among warps.
            if (max_keys > top_k && row_columns <= 16 / heads) {
                score = heads == 1   ? score_mma_kernel<1, 1>
                        : heads == 2 ? score_mma_kernel<2, 1>
                        : heads == 4 ? score_mma_kernel<4, 1>
                                     : score_mma_kernel<8, 1>;
                // Trade query reuse across tiles with parallel CTAs only on small grids.
                if (spread || grid.x <= 16 / grid.y) {
                    grid.x = (max_keys - 1) / (2 * kMmaKeys) + 1;
                    score  = heads == 1   ? score_mma_kernel<1, 1, 2>
                             : heads == 2 ? score_mma_kernel<2, 1, 2>
                             : heads == 4 ? score_mma_kernel<4, 1, 2>
                                          : score_mma_kernel<8, 1, 2>;
                }
            } else if (heads == 4 && max_keys > top_k && row_columns <= 32 / heads) {
                // Two warps a half of the rows, each with half of the keys.
                score = score_mma_kernel<4, 2>;
                if (spread || grid.x <= 16 / grid.y) {
                    grid.x = (max_keys - 1) / (2 * kMmaKeys) + 1;
                    score  = score_mma_kernel<4, 2, 2>;
                }
            }
// The build's architecture, not NINFERNO_HAS_CP_ASYNC: that is 1 in the host's pass of every build.
#if !defined(NINFERNO_BUILD_ARCH) || NINFERNO_BUILD_ARCH >= 80
            // Two key pages use 34 KiB. Keep at most two such CTAs
            // per SM. An expanded two-page grid retains its old kernel.
            const auto full   = (max_keys - 1) / (kMmaKeys * kMmaKeyTiles) + 1;
            const auto blocks = static_cast<std::int64_t>(full) * grid.y;
            if (max_keys > top_k && grid.x == full && blocks > sms && blocks <= 2LL * sms) {
                if (heads == 4 && row_columns <= 4)
                    score = score_mma_kernel<4, 1, 8, true>;
                else if (heads == 4 && row_columns <= 8)
                    score = score_mma_kernel<4, 2, 8, true>;
                else if (heads == 8 && row_columns <= 2)
                    score = score_mma_kernel<8, 1, 8, true>;
            }
#endif
