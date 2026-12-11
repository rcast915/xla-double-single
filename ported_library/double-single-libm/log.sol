
epsTarget = 2^-49;
f = log(1+_x_);

zmin = round(sqrt(2)/2,SG,RU);
zmax = round(sqrt(2),SG,RD);

istar = nearestint(2^8 * round(sqrt(2)/2,SG,RU));

rmin = 1;
rmax = -1;
for i from 0 to 181 do {
    zimin = max(zmin, round(2^-8 * (i + istar - 1/2),SG,RD)) * (1 - 2^-23);
    zimax = min(zmax, round(2^-8 * (i + istar + 1/2),SG,RU)) * (1 + 2^-23);
    w = round(1/(2^-8 * (i + istar)),SG,RN);
    rimin = (w * zimin - 1) * (1 - 2^-45);
    rimax = (w * zimax - 1) * (1 + 2^-45);
    rmin = min(rmin, rimin);
    rmax = max(rmax, rimax);
};

I = [rmin; rmax];


n = sup(guessdegree(1, I, epsTarget, x/f)) + 1;

p = fpminimax(f, [|1,...,n|], [|49, 49, SG...|], I);

plot(p/f-1,I);

eps = sup(supnorm(p,f,I,relative,2^-20));

rationalmode = on!;
"eps = 2^(", round(log2(eps), 12, RU), ")";

for k from 1 to n do {
    c = coeff(p, k);
    ch = round(c, SG, RN);
    cl = round(c-ch, SG, RN);
    if (c != (ch + cl)) then "CAUTION: the coefficient of degree ", k, " is not representable!";
    if (cl == 0) then {
       write("#define __LIBMDS_LOGDS_POLY_COEFF_", k);
       display = hexadecimal!;
       write("                ((__libmds_binary32_t) (", ch, "f))\n");
       display = decimal!;
    } else {
       write("#define __LIBMDS_LOGDS_POLY_COEFF_", k);
       display = hexadecimal!;
       write("_HI             ((__libmds_binary32_t) (", ch, "f))\n");
       display = decimal!;
       write("#define __LIBMDS_LOGDS_POLY_COEFF_", k);
       display = hexadecimal!;
       write("_LO             ((__libmds_binary32_t) (", cl, "f))\n");
       display = decimal!;
    };
};









