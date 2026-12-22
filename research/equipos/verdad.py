"""Etiquetas a mano: 60 seguimientos por vídeo y 3 recortes de cada uno. La primera letra es un equipo, la segunda el otro,
«o» ninguno de los dos (árbitro, portero, banquillo, público), «-» no se distingue."""
V = {
    "c438": ("wy", """yyy -o- www oo- ww- oow www www yy- ooo --y ww- wwy ww- -ww www www ww- yyw yyy
wwo yyy www yow www www yyy wyw wy- y-- w-w yyw -y- -yy yyy -ww www www oww www
-ow www yww --y ooo ywy yy- -yy www yy- www -oo yyy ooo yyy -yy y-y y-- www y--""".split()),
    "e2b6": ("wb", """ooo -bb bbo bwb --w ooo www -ww wbb boo oo- www --- bww ooo -wb www ooo wwb bbo
www bb- bbb o-o ooo www b-w --b www bbb bbb bbw ooo b-- wbb --- --- woo -oo bww
wwo ooo wwb bbb www ooo www wbo wbb oob wbb ooo bbb www bwb bbb bww ooo b-b www""".split()),
    "7ec8": ("ry", """ooo rrr ryy rrr ryr yyy y-r ooo ryr yyr ory ooo yyy yrr yrr ooo ooo rrr yyy yyy
ooo ryy yyy --- yyy rrr ooo ooo yyy yyy ooo ooo rrr rrr ooo yry yrr ooo rrr yoo
yry oyy ooo yyy ooo rrr yoy yyr ooo ooo yrr oyy yyr ooo yyy ooo yry rry --- ooo""".split()),
    "dd1a": ("yb", """yyy bbb yyy -b- yyy -b- b-b yyy bbb byb bb- ooy --- -bb ooo boo bbb ooo bbb ooo
bbb ooo byy yyb bb- yyy bbb bob byy bbb yyy b-b yyy yyy ooo yyb yyy obb bob yyy
ooo ooo ooy ooo ooo oyy oyy yby yyy ooo bbb ooo ooo yyy b-b yyb oby bb- yyy ooo""".split()),
    "9fa7": ("lr", """lll -oo lll llo rll rrr lll rrr llr lll ooo rrr l-l lll lll ooo ooo ooo ooo lll
rrr -ll rr- lll lll lll rrr ooo rrr rrr rrr rrr rrr ll- rrr lll l-l rrr rrr rrr
lll r-r rrr rrl rrl rrr ooo rrr -ll rrr rrr lll -rr rrr ll- lll llr r-- ooo lll""".split()),
    "e7b9": ("br", """bbb rrb bbb bbr rrr rrr -oo rrb bbb bbb ooo ooo bbb brr rrb brr rrr bbb ooo ooo
rrr rrr rbb rrr rr- bbb ooo bbb rbb rbb bbb rrr bbb rrr ooo brr ooo bbb rbb obb
rrr rbb rrb rrr rrr ooo ooo rrr orr bbb bbb rrr bbb bbb bbb rrr rrr bbb bbb bbb""".split()),
    "14f4": ("nr", """ooo nrr nn- rrr nrn ooo rnr nnr ooo nnr oon non -rr ooo nnn ooo nrr nnn nnn ooo
rnr ooo rrr ooo ooo rnn -nr nnn nrr nnn rrr ooo oo- ooo ror r-r nnn ooo nrn nrr
nnn nnn rrn rro rnn r-r ooo rnr rrn nnr -oo oon -oo rr- nrn rrr -rr nnn nnn ooo""".split()),
    "13d4": ("cr", """roo ccc ccc rcc ccc rrr ccc ooo ooo rrr rrr ccc rrr ccr ccc ooo rrr rrr rrr -cc
ooo rrr rrr ccc cco rrr rrr rrr rrr ooo ccc rr- rr- rrr ccc ccc rrr rrr ccc ccc
ccc ccc rrr rrr ccc ooo rcc rrr rcc rrr ooo ccc rrr ccc ooo ccc ccc ccc ccc rcc""".split()),
    "3f2f": ("rv", """rrr ooo rrr vrr voo vvv ooo vvr rrr ooo vvv vvv vvr vvv rrr ooo vvv rrr vvv rrv
rrr orr vvv rrr rrr vrr rrr rrv vvv rrr vvo vvr rrv rrr vvv vvv vvv vvv rrr vrv
v-- vrr vvv vvv vvv rrr ooo vvv oov vvv rrr vvv vvv vvv ooo vvv vrr vrr ooo rrr""".split()),
}
