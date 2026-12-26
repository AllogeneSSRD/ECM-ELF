// Flat vector drawings sized in viewBox coordinates, independent of monitor DPI.
const hexArt=`<svg data-static class="diagram hex-field" viewBox="0 0 630 122" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
 <defs>
  <pattern id="hexes" width="66" height="38" patternUnits="userSpaceOnUse">
    <path d="M11 0H33L44 19L33 38H11L0 19ZM44 19H66" stroke="#658699" stroke-width=".75" fill="none" opacity=".46"/>
    <circle cx="22" cy="19" r="1.8" fill="#526a79" opacity=".52"/>
  </pattern>
  <pattern id="tiny" width="11" height="11" patternUnits="userSpaceOnUse">
    <path d="M1 5L4 1L7 5Z" fill="#ee742e"/>
  </pattern>
  <linearGradient id="fade-grid"><stop stop-color="white" stop-opacity="0"/><stop offset=".18" stop-color="white"/><stop offset=".81" stop-color="white"/><stop offset="1" stop-color="white" stop-opacity="0"/></linearGradient>
  <mask id="fade-hex"><rect width="630" height="122" fill="url(#fade-grid)"/></mask>
 </defs>
 <g mask="url(#fade-hex)">
 <g transform="rotate(8 315 60)">
   <path fill="url(#hexes)" d="M0 -60H650V190H0Z"/>
   <path d="M231 -26V58H365V151H413V86H502V-20" stroke="#31d5f7" fill="none" stroke-width="34" opacity=".37"/>
   <g stroke="#182630" fill="none" stroke-width="1.35">
     <path d="M0 45H172V-70M0 51H172V180M178 -52V45H386V-30M178 51H386V190M392 -30V45H640M392 51H610"/>
     <path d="M216 5V92H375V161M218 91L299 91L299 35L472 35L472 140" stroke-dasharray="2 4"/>
   </g>
   <path d="M275 38L309 12L344 18L359 61L316 84L280 79Z" fill="url(#tiny)" opacity=".82"/>
   <g class="signal-path"><path d="M177 48H196" fill="none" stroke="#00addb" stroke-width="4"/></g>
   <path fill="#0b1c26" d="M181 54H208V65H181ZM395 55H421V66H395ZM446 27H485V33H446Z"/>
   <path fill="#04aedb" d="M181 54H190V65H181ZM482 27H490V33H482Z"/>
   <g fill="#ed6b26">${[95,127,211,239,299,315,348,359,449,487,505,556].map((x,i)=>`<path d="M${x} ${11+(i*43)%100}l4 -6l4 6Z"/>`).join('')}</g>
 </g>
 <g transform="translate(325 58)">
   <circle r="36" stroke="#19232c" stroke-width=".9" stroke-dasharray="20 3 6 4" fill="none"/>
   <circle r="27" stroke="#263338" stroke-dasharray="1 3" fill="none"/>
   <path d="M-50 0H-21M21 0H50M0 -51V-21M0 21V51" stroke="#13252e" stroke-width="1"/>
   <g class="target-rotor"><path d="M0 -41A41 41 0 0 1 35.5 -20M0 41A41 41 0 0 1 -35.5 20" fill="none" stroke="#fa7430" stroke-width="4"/></g>
   <path d="M0 -12L11 -6V6L0 12L-11 6V-6Z" fill="#13242d"/>
   <path d="M0 -7L6 3H-6Z" fill="#58deff"/>
 </g>
 </g>
</svg>`;
function deviceSymbol(kind){
  const paths={
    cpu:'M15 12H69V65H15ZM23 20H61V57H23ZM32 29H52V48H32ZM23 4V12M32 4V12M42 4V12M52 4V12M61 4V12M23 65V73M32 65V73M42 65V73M52 65V73M61 65V73M7 20H15M7 30H15M7 40H15M7 50H15M7 58H15M69 20H77M69 30H77M69 40H77M69 50H77M69 58H77',
    memory:'M4 21H80V55H4ZM10 29H21V46H10ZM27 29H38V46H27ZM45 29H56V46H45ZM62 29H73V46H62ZM10 55V61H35V55M40 55V61H73V55',
    gpu:'M3 18H81V54H3ZM11 26H32V46H11ZM53 26H74V46H53ZM21 22V50M7 36H36M64 22V50M49 36H78M40 18V54M12 54V60H24V54M29 54V60H62V54M3 14V61',
    npu:'M42 5L75 24V56L42 74L9 56V24ZM42 16L65 29V51L42 64L19 51V29ZM42 29L54 36V44L42 51L30 44V36ZM9 24L30 36M54 36L75 24M42 51V74'
  };
  return `<svg class="hardware" viewBox="0 0 84 80" aria-hidden="true"><path d="${paths[kind]||paths.cpu}" stroke="currentColor" stroke-width="1.5" fill="none"/></svg>`;
}
const navDrawing=`<svg viewBox="0 0 128 138" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width=".6">
  ${list(19,i=>`<path d="M-22 ${98+i*3}C${40+i*2} ${-30+i*6},${78-i} ${186-i*8},153 ${10+i*4}"/>`).join('')}
</g><path fill="currentColor" d="M78 26l9 15H69ZM78 16l4 7H74Z"/></svg>`;
