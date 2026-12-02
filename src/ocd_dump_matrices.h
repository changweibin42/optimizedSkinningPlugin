#pragma once

// Write alongside the existing V/B rows, using the mesh dump's call ID.
// Call once for each valid logical influence ID, including chain endpoints.
// Pass the raw matrices already captured for that same evaluation:
//   ocd_diagnostic::writeBoneMatrices(meshDump, dumpCallId, id,
//                                     bindPreM[id], poseM[id]);

#include <maya/MMatrix.h>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>

namespace ocd_diagnostic {

inline void writeBoneMatrices(std::ostream& dump, std::uint64_t call,
                              unsigned int logicalId,
                              const MMatrix& bindPre, const MMatrix& posed) {
    std::ostringstream row;
    row.imbue(std::locale::classic());
    row << "BM " << call << ' ' << logicalId
        << std::setprecision(std::numeric_limits<double>::max_digits10);
    const MMatrix* matrices[] = {&bindPre, &posed};
    for (const MMatrix* m : matrices) {
        for (unsigned int r = 0; r < 4; ++r) {
            for (unsigned int c = 0; c < 4; ++c) {
                row << ' ' << (*m)[r][c];
            }
        }
    }
    dump << row.str() << '\n';
}

}  // namespace ocd_diagnostic
