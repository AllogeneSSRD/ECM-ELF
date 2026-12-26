const fourPoint='M0 -13C1 -3 2 -1 8 0C2 1 1 3 0 13C-1 3 -2 1 -8 0C-2 -1 -1 -3 0 -13Z';
const starArt=`<svg data-static class="diagram star-field" viewBox="0 0 630 122" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
  <defs>
    <linearGradient id="planet-shade" x2=".86" y2="1"><stop stop-color="#ffe3eb"/><stop offset=".29" stop-color="#caacff"/><stop offset=".64" stop-color="#6472d8"/><stop offset="1" stop-color="#293963"/></linearGradient>
    <linearGradient id="star-ring"><stop stop-color="#6ab8ff" stop-opacity="0"/><stop offset=".27" stop-color="#83bdff"/><stop offset=".6" stop-color="#ffd6f5"/><stop offset="1" stop-color="#ff91cf" stop-opacity="0"/></linearGradient>
    <clipPath id="planet-clip"><circle r="40"/></clipPath>
  </defs>
  <g opacity=".8">${list(76,i=>`<circle cx="${12+(i*113)%597}" cy="${(i*i*39+i*5)%123}" r="${[.45,.7,.95,.6][i%4]}" fill="${i%4?'#9abeff':'#ffc4e1'}"/>`).join('')}</g>
  <g stroke="url(#star-ring)" fill="none" opacity=".46">
    <path d="M0 109Q160 30 330 51T647 7M0 106Q225 30 342 62T647 19"/>
    <path d="M33 13L155 45L194 24L316 83L423 26L515 71L612 33" stroke-dasharray="3 4"/>
  </g>
  <g transform="translate(313 61) rotate(-16)">
    <ellipse rx="205" ry="30" stroke="url(#star-ring)" stroke-width=".7" fill="none"/>
    <ellipse rx="145" ry="20" stroke="url(#star-ring)" stroke-width="2.4" fill="none"/>
    <circle r="53" stroke="#bcafff" stroke-opacity=".45" stroke-dasharray="1 4" fill="none"/>
    <g clip-path="url(#planet-clip)">
      <circle r="40" fill="url(#planet-shade)"/>
      <g class="clouds">
        ${[-1,0,1].map(i=>`<g transform="translate(${i*96} 0)"><path fill="#524cb8" opacity=".54" d="M0 -18Q25 -29 38 -13T71 -7L96 -18V40H0Z"/>
        <path fill="#b99aed" d="M0 -12Q22 -22 44 -9T96 -12V-9Q63 6 39 -7T0 -9Z"/>
        <path fill="#313969" d="M0 16L24 13L36 19L66 6L80 10L96 16V43H0Z"/>
        <path fill="#8281ef" d="M0 19Q24 14 44 22T96 19V28Q70 36 38 26T0 28Z"/></g>`).join('')}
      </g>
      <path d="M-33 -24Q14 -50 18 -3T-20 34A40 40 0 0 0 41 9V-49H-38Z" fill="#282965" opacity=".37"/>
    </g>
    <path d="M-145 0A145 20 0 0 0 145 0" fill="none" stroke="url(#star-ring)" stroke-width="3"/>
    <g class="moon-orbit"><circle cx="50" r="3.2" fill="#ffb4e2"/></g>
  </g>
  ${[[156,46,1],[212,83,.65],[387,29,1.32],[458,79,.9],[478,48,.42],[117,77,.38],[515,69,.5],[188,23,.46]].map(([x,y,k],i)=>`<g transform="translate(${x} ${y}) scale(${k})"><path class="shine s${i%3}" fill="${i%2?'#83daff':'#ffd8f1'}" d="${fourPoint}"/></g>`).join('')}
</svg>`;

// Vector artwork from the station prototype, built only on first archive visit.
// Decorative layers never interpolate text from a result file.
function createAtlasArt(){
  const repeat=(n,fn)=>list(n,fn).join('');
  function star(x,y,r,color='#fff4eb',ratio=.49){
    return `<path stroke="none" transform="translate(${x} ${y}) scale(${r*ratio} ${r})" fill="${color}" d="M0 -1C.08 -.22 .18 -.09 1 0Q.12 .07 0 1Q-.12 .07 -1 0Q-.08 -.1 0 -1Z"/>`;
  }
  function field(n,w,h){
    const rand=i=>Math.abs(Math.sin(i*85.31+10.8)*58431)%1;
    return repeat(n,i=>{
      const x=+(rand(i*3)*w).toFixed(1),y=+(rand(i*3+1)*h).toFixed(1);
      return i%10===0?star(x,y,3+rand(i+41)*11,i%3?'#ffd6f0':'#d3fbff'):`<circle cx="${x}" cy="${y}" r="${(rand(i*3+2)*1.7+.28).toFixed(1)}" fill="${i%4?'#9cb1ee':'#ffdae8'}"/>`;
    });
  }

  const quill=`<svg viewBox="0 0 120 338" aria-hidden="true" class="atlas-quill">
    <defs><linearGradient id="atlas-tip" x2=".1" y2="1">
      <stop stop-color="#fff5c9"/><stop offset=".35" stop-color="#ffc8ed"/><stop offset=".76" stop-color="#9467d9"/><stop offset="1" stop-color="#4856b5"/></linearGradient></defs>
    <path fill="url(#atlas-tip)" stroke="#fff4de" stroke-width="2" d="M16 283Q-7 201 22 125L32 148L26 105Q37 74 53 57L59 79L61 46Q83 22 104 7Q127 61 109 110L92 128L108 121Q103 145 93 163L58 188L88 177Q76 209 16 283Z"/>
    <path d="M10 336Q27 192 98 31M45 153L41 110M39 174L82 123M32 211L26 170M63 106L83 77" stroke="#fffbef" stroke-width="3" fill="none"/>
    <path d="M7 334L16 264L47 239L26 272L21 304Z" fill="#e4ba82"/>
    ${star(58,133,20)}${star(89,77,11)}${star(49,213,11)}
  </svg>`;
  const landscape=`<svg class="atlas-land" aria-hidden="true" viewBox="0 0 1800 960" preserveAspectRatio="none">
    <defs>
     <linearGradient id="atlas-dusk" x2="0" y2="1">
       <stop stop-color="#0d1538"/><stop offset=".32" stop-color="#283d88"/><stop offset=".61" stop-color="#766ec3"/><stop offset=".735" stop-color="#dfbded"/><stop offset=".739" stop-color="#7667b1"/><stop offset="1" stop-color="#121737"/>
     </linearGradient>
     <radialGradient id="atlas-dawn"><stop stop-color="#ffdeef"/><stop offset="1" stop-color="#d7bfff" stop-opacity="0"/></radialGradient>
    </defs>
    <rect width="1800" height="960" fill="url(#atlas-dusk)"/>
    <ellipse cx="900" cy="648" rx="818" ry="248" fill="url(#atlas-dawn)"/>
    ${[-1,1].map(n=>`<g transform="translate(900 0) scale(${n} 1)">
      <path d="M42 708L210 681L323 686L411 642L495 646L704 567L756 624L920 542V709Z" fill="#6466ae" opacity=".61"/>
      <path d="M399 710L594 684L683 653L723 666L745 658L802 568L848 578L880 497L920 477V710Z" fill="#383e82"/>
      <path d="M671 658L753 520L784 533L751 553L704 662M721 666L785 530L795 537L750 654M723 549L746 508L814 534L802 557Z" fill="#333975"/>
      <path d="M700 711L754 693L799 610L862 595L907 608V710Z" fill="#212957"/>
      <path d="M483 821L551 793L595 786L635 811L720 814L814 763L939 755V952Z" fill="#252a59" opacity=".7"/>
      <path d="M0 960L249 887L452 913L555 881L755 885L852 827L920 807V960Z" fill="#141b41"/>
      <g class="atlas-water">${repeat(39,i=>`<path d="M${(i*211)%896} ${713+(i*101)%158}h${(i*53)%115+15}" stroke="#ebdaff" opacity=".34" stroke-width="${i%3+1}"/>`)}
      </g><g class="atlas-petals">${repeat(32,i=>`<path d="M-9 0Q-5 -6 9 0Q-3 7 -9 0" transform="translate(${260+(i*179)%633} ${550+Math.sin(i*2.09)*116+(i*31)%79}) rotate(${i*179})" fill="${i%2?'#ffe8fa':'#ffc3eb'}"/>`)}</g>
    </g>`).join('')}
  </svg>`;
  const vault=`<svg aria-hidden="true" class="atlas-vault" viewBox="0 0 1800 960" preserveAspectRatio="xMidYMid slice">
    <g class="atlas-dust">${field(260,1800,960)}</g>
    <g transform="translate(900 475)" fill="none" stroke="#b3adf1" stroke-width="1">
      <g opacity=".31">${[335,398,436,570,635,745,756].map((v,i)=>`<circle r="${v}" ${i%2?'stroke-dasharray="2 9"':''}/>`).join('')}
      <ellipse rx="992" ry="313" transform="rotate(-18)"/>
      <ellipse rx="987" ry="320" transform="rotate(18)"/>
      ${repeat(72,i=>`<path transform="rotate(${i*5})" d="M0 -741v${i%3?10:30}"/>`)}
      </g>
      ${[-1,1].map(s=>`<g transform="scale(${s} 1)">
      <path d="M770 -500V-211L712 -153M823 511V187L784 148M805 -480V-255" opacity=".54"/>
      ${star(712,-153,38,'#f4d597')}${star(784,148,22)}${star(513,189,16)}${star(805,-255,11)}
      <path d="M630 -480V-336M704 480V302" opacity=".58"/>
      <circle cx="630" cy="-329" r="6"/><circle cx="704" cy="294" r="8"/>
      </g>`).join('')}
    </g></svg>`;

  function dial(){
    const gold='#f1d7a1';
    return `<svg viewBox="-310 -374 620 748" aria-hidden="true" fill="none" stroke="${gold}">
    <path fill="#212657" stroke-width="3" d="M-278 347V-120Q-278 -261 0 -350Q278 -261 278 -120V347Z"/>
    <path stroke-width="8" d="M-264 332V-116Q-264 -251 0 -335Q264 -251 264 -116V332Z"/>
    <path d="M-247 303V-128Q-247 -239 0 -319Q247 -239 247 -128V303Z"/>
    <g stroke="none" transform="translate(-215 -206)">${field(122,430,403)}</g>
    ${[-1,1].map(sign=>`<g transform="scale(${sign} 1)"><path fill="#5457a7" d="M210 -338H291V329H282V-329H210Z"/><path d="M20 -350H279V-99M260 221L164 320H15M264 159L103 321"/><path fill="${gold}" d="M140 -330H268V-215Q233 -294 140 -330"/><circle cx="248" cy="-307" r="35" fill="#272e6a"/>${star(248,-307,28,gold)}<path fill="#9393eb" d="M273 250L283 175L273 41L263 175Z"/></g>`).join('')}
    <g transform="translate(0 5)"><circle r="229" fill="#191e4c"/><circle r="220" stroke-width="3"/><circle r="177"/><circle r="169" stroke-dasharray="1 5" stroke-width="3"/>
    ${repeat(24,i=>`<g transform="rotate(${i*15}) translate(0 -199)"><circle r="16" fill="#5256a8"/><path d="M0 -16A16 16 0 1 1 0 16Q${Math.cos(i*Math.PI/12)*32} 0 0 -16" fill="#ffefd2" stroke="none"/></g>`)}
    ${repeat(16,i=>`<g transform="rotate(${22.5*i})"><path d="M0 -165L-8 -129L0 -107L8 -129Z" fill="${i%2?'#8170d1':'#e2b3ea'}"/></g>`)}
    <g class="atlas-wheel">${repeat(12,i=>`<path transform="rotate(${30*i})" fill="${i%2?'#cad5ff':'#ffaee3'}" d="M-4 0Q-95 -40 -12 -137Q-48 -60 17 -35Z"/>`)}</g>
    <circle r="55" fill="#303272" stroke-width="3"/>${star(0,0,75,'#fff5e0',.7)}
    <path d="M-161 162Q-23 279 161 162M-195 170L0 277L195 170"/></g>
    ${star(0,-274,48,'#ffefd2')}${star(0,295,47,gold)}
    </svg>`;
  }
  function seal(j){
    return `<svg viewBox="-220 -220 440 440" fill="none" stroke="currentColor" aria-hidden="true">
    <circle r="196" stroke-dasharray="2 4"/><circle r="183"/>
    ${repeat(144,i=>`<path transform="rotate(${2.5*i})" d="M0 -189v${i%6?3:10}"/>`)}
    ${repeat(94,i=>`<ellipse cx="${(Math.sin(i/47*Math.PI*(j+3))*39).toFixed(2)}" rx="134" ry="${40+j*5}" stroke-width=".85" transform="rotate(${(i*360/94).toFixed(2)})"/>`)}
    <circle r="28" fill="currentColor"/><path fill="#eceee9" d="M-21 0Q0 0 0 -24Q0 0 21 0Q0 0 0 24Q0 0 -21 0"/></svg>`;
  }
  return {sky:landscape+vault,quill,cover:dial(),seal};
}
