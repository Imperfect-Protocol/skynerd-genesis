/**
 * Technical-drawing background for the full-screen pretraining page.
 * Converted from the supplied delta-wing drone orthographic SVG sheet.
 */
export function deltaWingBackgroundSvg(): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1000" viewBox="0 0 1600 1000" preserveAspectRatio="xMidYMid meet">
  <title>Fictional delta-wing drone — technical projections</title>
  <desc>Orthographic top, front and side views of a compact, tailless delta-wing jet drone on a charcoal technical drawing sheet.</desc>
  <defs>
    <style>
      .bg{fill:#1c2227}.line{fill:none;stroke:#8d9aa3;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
      .thin{fill:none;stroke:#68757e;stroke-width:1.15;stroke-linecap:round;stroke-linejoin:round}
      .dash{fill:none;stroke:#4d5961;stroke-width:1;stroke-dasharray:12 9}
      .txt{fill:#98a5ad;font:18px 'DejaVu Sans Mono',monospace;letter-spacing:.5px}
      .small{fill:#7d8a92;font:14px 'DejaVu Sans Mono',monospace}
      .head{fill:#b3bec5;font:20px 'DejaVu Sans Mono',monospace;letter-spacing:1px}
      .panel{fill:none;stroke:#7d8a92;stroke-width:1.2}
    </style>
    <marker id="arrow" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto-start-reverse">
      <path d="M0 0 L8 4 L0 8" fill="none" stroke="#7d8a92" stroke-width="1"/>
    </marker>
  </defs>
  <rect class="bg" width="1600" height="1000"/>
  <rect x="28" y="28" width="1544" height="944" class="thin" opacity=".55"/>
  <text x="58" y="67" class="head">UNMANNED DELTA-WING AIRCRAFT</text>
  <text x="58" y="94" class="small">CONCEPT STUDY / ORTHOGRAPHIC PROJECTIONS</text>
  <text x="1540" y="67" class="small" text-anchor="end">DRAWING 01 — NTS</text>
  <path d="M58 112 H1540" class="thin"/>

  <text x="60" y="151" class="head">01 / TOP VIEW</text>
  <g transform="translate(0 10)">
    <g transform="translate(1100 0) scale(-1 1)">
    <path d="M170 395 L815 180 L905 180 L885 395 L905 610 L815 610 Z" class="line"/>
    <path d="M170 395 Q250 366 350 365 L790 365 L885 378 L930 395 L885 412 L790 425 L350 425 Q250 424 170 395 Z" class="line"/>
    <path d="M310 348 L310 442 M430 307 L430 483 M565 262 L565 528 M700 217 L700 573 M815 180 L815 610" class="thin"/>
    <path d="M310 365 L310 425 M430 365 L430 425 M565 365 L565 425 M700 365 L700 425" class="thin"/>
    <path d="M255 395 Q275 357 370 357 L438 365 Q470 395 438 425 L370 433 Q275 433 255 395 Z" class="line"/>
    <path d="M370 359 L370 431 M438 365 Q452 395 438 425" class="thin"/>
    <rect x="535" y="382" width="45" height="26" rx="4" class="thin"/>
    <path d="M790 365 L790 425 M805 369 L805 421 M820 373 L820 417" class="thin"/>
    <path d="M885 378 L930 384 L930 406 L885 412" class="line"/>
    <path d="M895 385 L930 389 M895 405 L930 401" class="thin"/>
    <path d="M610 263 L610 345 M610 445 L610 527 M730 222 L730 344 M730 446 L730 568" class="thin"/>
    <path d="M120 395 H980" class="dash"/>
    <path d="M535 160 V630" class="dash"/>
    </g>
    <path d="M170 155 V175 M905 155 V175 M170 165 H905" class="thin" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
    <text x="538" y="148" class="txt" text-anchor="middle">LENGTH 8.28 m</text>
    <path d="M950 180 H975 M950 610 H975 M965 180 V610" class="thin" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
    <text x="990" y="398" class="txt" transform="rotate(90 990 398)" text-anchor="middle">WINGSPAN 11.00 m</text>
  </g>

  <rect x="1110" y="155" width="410" height="280" class="panel"/>
  <text x="1132" y="188" class="head">DESIGN TARGETS</text>
  <path d="M1130 202 H1500" class="thin"/>
  <g class="txt">
    <text x="1132" y="238">Configuration</text><text x="1488" y="238" text-anchor="end">C172-inspired trainer</text>
    <text x="1132" y="274">Length</text><text x="1488" y="274" text-anchor="end">8.28 m</text>
    <text x="1132" y="310">Wingspan</text><text x="1488" y="310" text-anchor="end">11.00 m</text>
    <text x="1132" y="346">Height</text><text x="1488" y="346" text-anchor="end">2.72 m</text>
    <text x="1132" y="382">Wing area</text><text x="1488" y="382" text-anchor="end">16.17 m²</text>
    <text x="1132" y="418">Mass</text><text x="1488" y="418" text-anchor="end">1111 kg</text>
  </g>

  <text x="60" y="704" class="head">02 / FRONT VIEW</text>
  <g>
    <path d="M65 820 L250 790 L370 758 L420 748 L470 758 L590 790 L775 820" class="line"/>
    <path d="M65 820 Q250 817 370 810 Q420 804 470 810 Q590 817 775 820" class="line"/>
    <path d="M370 758 Q420 720 470 758 L485 806 Q420 835 355 806 Z" class="line"/>
    <ellipse cx="420" cy="782" rx="30" ry="43" class="line"/>
    <path d="M390 782 Q420 752 450 782 M390 790 Q420 820 450 790" class="thin"/>
    <path d="M65 820 H775 M420 730 V850" class="dash"/>
    <path d="M65 875 V830 M775 875 V830 M65 865 H775" class="thin" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
    <text x="420" y="895" class="txt" text-anchor="middle">WINGSPAN 11.00 m</text>
    <path d="M510 748 H535 M510 820 H535 M525 748 V820" class="thin" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
    <text x="548" y="782" class="small">HEIGHT</text><text x="548" y="802" class="small">2.72 m</text>
  </g>

  <text x="850" y="704" class="head">03 / SIDE VIEW</text>
  <g>
    <g transform="translate(2365 0) scale(-1 1)">
    <path d="M850 824 L950 802 Q985 770 1040 770 L1105 790 L1455 800 L1515 815 L1515 837 L1455 850 L1100 850 L1000 844 Z" class="line"/>
    <path d="M850 824 Q980 824 1080 818 L1455 818 L1515 815" class="thin"/>
    <path d="M850 824 Q960 840 1100 838 L1455 842 L1515 837" class="thin"/>
    <path d="M950 802 Q980 764 1040 770 Q1075 773 1105 790 L1088 800 L980 808 Z" class="line"/>
    <path d="M1038 771 L1020 804 M1074 779 L1060 805" class="thin"/>
    <path d="M1455 800 L1515 805 L1515 845 L1455 850 Z" class="line"/>
    <path d="M1470 804 V846 M1484 805 V844 M1498 806 V842" class="thin"/>
    <path d="M1120 800 V846 M1260 802 V847 M1380 802 V848" class="thin"/>
    <path d="M850 824 H1540" class="dash"/>
    </g>
    <path d="M850 900 V850 M1515 900 V850 M850 890 H1515" class="thin" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
    <text x="1182" y="920" class="txt" text-anchor="middle">LENGTH 8.28 m</text>
  </g>

  <path d="M58 945 H1540" class="thin"/>
  <text x="60" y="965" class="small">SCHEMATIC CONCEPT — NOT FOR CONSTRUCTION</text>
  <text x="1540" y="965" class="small" text-anchor="end">IMPERFECT PROTOCOL / CONCEPT ART</text>
</svg>`;
}
